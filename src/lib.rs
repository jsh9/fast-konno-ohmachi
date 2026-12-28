//! Konno-Ohmachi spectral smoothing.

use std::sync::Arc;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PyType};

use crate::kernel::{bad_core_count, parse_method, smooth_signal, Cores, KernelError, Plan};

mod bounds;
mod cells;
mod direct;
mod far;
mod grid;
mod kernel;
mod parallel;
mod simd;
mod sliding;
mod tables;

/// ``(copyreg.__newobj_ex__, (cls, args, kwargs))`` for ``__reduce__``.
type Reduce<'py> = (
    Bound<'py, PyAny>,
    (
        Bound<'py, PyType>,
        (Bound<'py, PyArray1<f64>>, f64),
        Bound<'py, PyDict>,
    ),
);

fn value_error(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

/// Bad arguments raise ``ValueError``; weights that do not fit raise ``MemoryError``.
fn kernel_error(err: KernelError) -> PyErr {
    match err {
        KernelError::Invalid(message) => PyValueError::new_err(message),
        KernelError::Memory(message) => PyMemoryError::new_err(message),
    }
}

/// Extracts ``n_cores``. An integer too large for ``isize`` is out of range like
/// any other count above the CPU limit, so it raises ``ValueError`` rather than
/// the ``OverflowError`` a plain ``isize`` argument would.
fn n_cores_arg(obj: &Bound<'_, PyAny>) -> PyResult<Option<isize>> {
    if obj.is_none() {
        return Ok(None);
    }
    match obj.extract::<isize>() {
        Ok(n) => Ok(Some(n)),
        Err(err) if err.is_instance_of::<PyOverflowError>(obj.py()) => {
            Err(kernel_error(bad_core_count(obj, obj.gt(0)?)))
        }
        Err(err) => Err(err),
    }
}

fn unreadable(err: impl ToString) -> PyErr {
    value_error(format!(
        "could not read a numeric array: {}",
        err.to_string()
    ))
}

fn not_real(what: impl std::fmt::Display) -> PyErr {
    PyTypeError::new_err(format!("expected real numbers, got {what}"))
}

fn complex_error() -> PyErr {
    not_real("complex ones; smooth the amplitudes of a complex spectrum, numpy.abs(spectrum)")
}

/// Raises ``TypeError`` for anything but real numbers in an array of objects.
/// NumPy would parse text, cut off imaginary parts, count the days of a date,
/// and turn ``None`` into NaN.
fn check_objects(array: &Bound<'_, PyAny>) -> PyResult<()> {
    let py = array.py();
    let (numbers, numpy) = (py.import("numbers")?, py.import("numpy")?);
    let decimal = py.import("decimal")?.getattr("Decimal")?;
    let real = (numbers.getattr("Real")?, decimal, numpy.getattr("bool_")?).into_pyobject(py)?;
    // To NumPy, a time difference is an integer.
    let duration = numpy.getattr("timedelta64")?;
    // Other classes seen so far, and whether all of their instances are real
    // numbers. If not, every one has to be asked.
    let mut known: Vec<(Bound<'_, PyType>, bool)> = Vec::new();
    for item in array.getattr("flat")?.try_iter()? {
        let item = item?;
        if item.is_exact_instance_of::<PyFloat>()
            || item.is_exact_instance_of::<PyInt>()
            || item.is_exact_instance_of::<PyBool>()
        {
            continue;
        }
        let class = item.get_type();
        let all_real = match known.iter().find(|(known, _)| known.is(&class)) {
            Some(&(_, all_real)) => all_real,
            None => {
                let all_real = class.is_subclass(&real)? && !class.is_subclass(&duration)?;
                known.push((class, all_real));
                all_real
            }
        };
        if all_real {
            continue;
        }
        // An array without dimensions, or a proxy of one, says what it holds, but
        // its class does not.
        let kind = item
            .getattr("dtype")
            .and_then(|dtype| dtype.getattr("kind")?.extract::<char>());
        match kind {
            Ok('b' | 'i' | 'u' | 'f') => {}
            Ok('c') => return Err(complex_error()),
            Err(_) if item.is_instance(&real)? => {}
            Err(_) if item.is_instance(&numbers.getattr("Complex")?)? => {
                return Err(complex_error());
            }
            _ => return Err(not_real(format!("an array with {}", item.repr()?))),
        }
    }
    Ok(())
}

/// `numpy.require(array, float64, ["C", "A"])`: C-contiguous, aligned, native
/// float64, flattened first when `flatten` is set. A contiguous array can
/// still be misaligned (a byte buffer with an odd offset), so contiguity alone
/// is not enough. The result is a view of `obj` when it already qualifies, so
/// the kernel reads the caller's buffer without a copy.
///
/// NumPy would convert almost anything, and only warn when it drops an
/// imaginary part, so other types than numbers raise ``TypeError`` here.
fn f64_array<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    flatten: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = py.import("numpy")?;
    let mut array = numpy.call_method1("asarray", (obj,))?;
    let dtype = array.getattr("dtype")?;
    match dtype.getattr("kind")?.extract::<char>()? {
        'b' | 'i' | 'u' | 'f' => {}
        'O' => check_objects(&array)?,
        'c' => return Err(complex_error()),
        _ => return Err(not_real(format!("dtype {dtype}"))),
    }
    if flatten {
        array = array.call_method0("ravel")?;
    }
    numpy.call_method1(
        "require",
        (array, numpy.getattr("float64")?, vec!["C", "A"]),
    )
}

fn f64_array_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    // The common case, without the three calls into NumPy: on short spectra
    // they would take longer than the smoothing.
    if let Ok(array) = obj.cast::<PyArray1<f64>>() {
        if array.is_c_contiguous() && array.data().is_aligned() {
            return Ok(array.clone());
        }
    }
    f64_array(py, obj, true)?
        .cast_into::<PyArray1<f64>>()
        .map_err(unreadable)
}

fn f64_array_2d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if let Ok(array) = obj.cast::<PyArray2<f64>>() {
        if array.is_c_contiguous() && array.data().is_aligned() {
            return Ok(array.clone());
        }
    }
    let array = f64_array(py, obj, false)?;
    let ndim: usize = array.getattr("ndim")?.extract()?;
    if ndim != 2 {
        return Err(value_error(
            "signals must be a 2-D array of shape (n_records, n_freq)",
        ));
    }
    array.cast_into::<PyArray2<f64>>().map_err(unreadable)
}

/// Hand the result to NumPy without copying it.
fn matrix_out(
    py: Python<'_>,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let array = Array2::from_shape_vec((rows, cols), data)
        .map_err(|err| value_error(format!("could not shape the result: {err}")))?;
    Ok(array.into_pyarray(py))
}

/// Smooth one spectrum with the Konno-Ohmachi window.
///
/// Parameters
/// ----------
/// signal : array-like
///     Spectrum samples, one per ``freq_in`` value.
/// freq_in : array-like
///     Frequency of each input sample, in hertz. Finite, positive, and
///     strictly increasing.
/// bandwidth : float, optional
///     Konno-Ohmachi bandwidth ``b``. Lower values smooth more. Default is 40.
/// freq_out : array-like, optional
///     Frequencies at which to write the smooth. Finite, positive, and strictly
///     increasing. Defaults to ``freq_in``.
/// method : {"exact", "truncated"}, optional
///     ``"exact"`` sums the published window over every input frequency.
///     ``"truncated"`` truncates the window at ``|b log10(f / fc)| = 3``, its
///     main lobe, as some other implementations do. It is slower on all but
///     short spectra. An output frequency with no input sample inside the
///     truncated window uses the full window instead. Default is ``"exact"``.
/// n_cores : int or None, optional
///     How many cores to use. ``None`` uses every logical CPU available to
///     the process. A value below 1 or above that count raises
///     ``ValueError``. Default is 1.
#[pyfunction]
#[pyo3(signature = (signal, freq_in, bandwidth=40.0, *, freq_out=None, method="exact", n_cores=1))]
fn smooth<'py>(
    py: Python<'py>,
    signal: &Bound<'py, PyAny>,
    freq_in: &Bound<'py, PyAny>,
    bandwidth: f64,
    freq_out: Option<&Bound<'py, PyAny>>,
    method: &str,
    #[pyo3(from_py_with = n_cores_arg)] n_cores: Option<isize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let signal = f64_array_1d(py, signal)?.readonly();
    let signal = signal.as_slice().map_err(unreadable)?;
    let freq_in = f64_array_1d(py, freq_in)?.readonly();
    let freq_in = freq_in.as_slice().map_err(unreadable)?;
    let freq_out = freq_out
        .map(|values| f64_array_1d(py, values))
        .transpose()?
        .map(|values| values.readonly());
    let freq_out = match &freq_out {
        Some(values) => values.as_slice().map_err(unreadable)?,
        None => freq_in,
    };
    let method = parse_method(method).map_err(kernel_error)?;
    let cores = Cores::new(n_cores).map_err(kernel_error)?;
    let smoothed = py
        .detach(|| smooth_signal(freq_in, freq_out, signal, bandwidth, method, cores))
        .map_err(kernel_error)?;
    Ok(PyArray1::from_vec(py, smoothed))
}

/// Everything about Konno-Ohmachi smoothing that depends only on the frequencies.
///
/// Build this once when many spectra share ``freq_in``, ``freq_out``, and
/// ``bandwidth``. :meth:`apply` then skips that part, and :meth:`apply_many`
/// smooths a whole batch. Results agree with those of :func:`smooth` to about
/// nine digits or more.
///
/// Short spectra store the weight of every (input, output) pair, up to 64 MiB
/// of them. Longer ones store a few values per frequency, so memory grows with
/// ``len(freq_in) + len(freq_out)``, not with their product.
///
/// The attributes ``freq_in``, ``freq_out``, ``bandwidth`` and ``method`` read
/// back the constructor arguments, and the object pickles and copies by
/// rebuilding from them.
#[pyclass(name = "PrecomputedWeights", module = "fast_konno_ohmachi", frozen)]
struct PrecomputedWeights {
    plan: Plan,
}

#[pymethods]
impl PrecomputedWeights {
    #[new]
    #[pyo3(signature = (freq_in, bandwidth=40.0, *, freq_out=None, method="exact"))]
    fn new(
        py: Python<'_>,
        freq_in: &Bound<'_, PyAny>,
        bandwidth: f64,
        freq_out: Option<&Bound<'_, PyAny>>,
        method: &str,
    ) -> PyResult<Self> {
        let read = |values: &Bound<'_, PyAny>| -> PyResult<Arc<[f64]>> {
            let values = f64_array_1d(py, values)?.readonly();
            Ok(values.as_slice().map_err(unreadable)?.into())
        };
        let freq_in = read(freq_in)?;
        let freq_out = match freq_out {
            Some(values) => read(values)?,
            None => Arc::clone(&freq_in),
        };
        let method = parse_method(method).map_err(kernel_error)?;
        let plan = py
            .detach(move || Plan::new(freq_in, freq_out, bandwidth, method))
            .map_err(kernel_error)?;
        Ok(Self { plan })
    }

    /// Frequency of each input sample, in hertz.
    #[getter]
    fn freq_in<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.plan.freq_in)
    }

    /// Frequencies at which the smooth is written.
    #[getter]
    fn freq_out<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.plan.freq_out)
    }

    /// Konno-Ohmachi bandwidth ``b``.
    #[getter]
    fn bandwidth(&self) -> f64 {
        self.plan.bandwidth
    }

    /// ``"exact"`` or ``"truncated"``.
    #[getter]
    fn method(&self) -> &'static str {
        self.plan.method.name()
    }

    fn __repr__(&self) -> String {
        format!(
            "PrecomputedWeights(n_in={}, n_out={}, bandwidth={:?}, method='{}')",
            self.plan.freq_in.len(),
            self.plan.freq_out.len(),
            self.plan.bandwidth,
            self.method()
        )
    }

    /// ``pickle`` and ``copy`` rebuild the weights from the constructor
    /// arguments. ``copyreg.__newobj_ex__`` calls ``cls.__new__(cls, *args,
    /// **kwargs)`` and, unlike ``__getnewargs_ex__``, works for every pickle
    /// protocol, 0 and 1 included.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduce<'py>> {
        let py = slf.py();
        let this = slf.get();
        let kwargs = PyDict::new(py);
        kwargs.set_item("freq_out", this.freq_out(py))?;
        kwargs.set_item("method", this.method())?;
        let rebuild = py.import("copyreg")?.getattr("__newobj_ex__")?;
        let args = (this.freq_in(py), this.plan.bandwidth);
        Ok((rebuild, (slf.get_type(), args, kwargs)))
    }

    /// Smooth one spectrum.
    #[pyo3(signature = (signal, n_cores=1))]
    fn apply<'py>(
        &self,
        py: Python<'py>,
        signal: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = n_cores_arg)] n_cores: Option<isize>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let signal = f64_array_1d(py, signal)?.readonly();
        let signal = signal.as_slice().map_err(unreadable)?;
        let cores = Cores::new(n_cores).map_err(kernel_error)?;
        let smoothed = py
            .detach(|| self.plan.apply(signal, cores))
            .map_err(kernel_error)?;
        Ok(PyArray1::from_vec(py, smoothed))
    }

    /// Smooth a batch of spectra.
    ///
    /// ``signals`` has shape ``(n_records, n_freq)``. ``n_cores`` defaults to
    /// every logical CPU available to the process. A value below 1 or above
    /// that count raises ``ValueError``.
    #[pyo3(signature = (signals, n_cores=None))]
    fn apply_many<'py>(
        &self,
        py: Python<'py>,
        signals: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = n_cores_arg)] n_cores: Option<isize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let signals = f64_array_2d(py, signals)?;
        let signals = signals.readonly();
        let dims = signals.dims();
        let (rows, cols) = (dims[0], dims[1]);
        let signals: &[f64] = if signals.is_empty() {
            &[]
        } else {
            signals.as_slice().map_err(unreadable)?
        };
        let cores = Cores::new(n_cores).map_err(kernel_error)?;
        let n_out = self.plan.freq_out.len();
        let smoothed = py
            .detach(|| self.plan.apply_many(signals, rows, cols, cores))
            .map_err(kernel_error)?;
        matrix_out(py, smoothed, rows, n_out)
    }
}

#[pymodule]
fn fast_konno_ohmachi(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(smooth, m)?)?;
    m.add_class::<PrecomputedWeights>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
