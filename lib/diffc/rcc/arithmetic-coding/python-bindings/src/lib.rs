use arithmetic_coding::buffer;
use pyo3::{exceptions::PyValueError, prelude::*};

mod zipf;
use zipf::ZipfModel;

#[pyfunction]
fn encode_zipf(s_values: Vec<f64>, n_values: Vec<u32>, numbers: Vec<u32>) -> PyResult<Vec<u8>> {
    let model = ZipfModel::new(s_values, n_values);
    buffer::encode_to_vec(model, numbers).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn decode_zipf(s_values: Vec<f64>, n_values: Vec<u32>, encoded: Vec<u8>) -> PyResult<Vec<u32>> {
    // Each parameter pair describes one symbol in this payload.
    let count = n_values.len();
    let model = ZipfModel::new(s_values, n_values);
    buffer::decode_from_slice(model, &encoded, count)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymodule]
fn zipf_encoding(_py: Python<'_>, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_zipf, m)?)?;
    m.add_function(wrap_pyfunction!(decode_zipf, m)?)?;
    Ok(())
}
