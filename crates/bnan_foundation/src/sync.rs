use std::sync::{Arc, Mutex};

pub type ArcMut<T> = Arc<Mutex<T>>;

pub fn make_arcmut<T>(data: T) -> ArcMut<T> {
    Arc::new(Mutex::new(data))
}
