use serde::Serialize;
use serde::de::DeserializeOwned;

pub trait Component: 'static + Send + Sized + Serialize + DeserializeOwned {}
