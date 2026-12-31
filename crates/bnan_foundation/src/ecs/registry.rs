use std::any::TypeId;
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use crate::ecs::storage::{AnyStorage, ComponentStorage};
use crate::ecs::component::Component;

type DeserializeFn = fn(&[u8]) -> Result<(TypeId, Box<dyn AnyStorage>), Box<bincode::ErrorKind>>;
type SerializeFn = fn(&dyn std::any::Any) -> Result<Vec<u8>, Box<bincode::ErrorKind>>;

pub struct ComponentRegistry {
    deserializers: HashMap<String, DeserializeFn>,
    serializers: HashMap<TypeId, SerializeFn>,
    type_names: HashMap<TypeId, String>,
}

impl ComponentRegistry {
    fn new() -> Self {
        Self {
            deserializers: HashMap::new(),
            serializers: HashMap::new(),
            type_names: HashMap::new(),
        }
    }

    pub fn register<T: Component>(&mut self, type_name: &str) {
        let type_id = TypeId::of::<T>();
        self.type_names.insert(type_id, type_name.to_string());
        
        // Create a serialization function for this component type
        self.serializers.insert(
            type_id,
            |any| {
                let storage = any.downcast_ref::<ComponentStorage<T>>()
                    .ok_or_else(|| Box::new(bincode::ErrorKind::Custom("Type mismatch".to_string())))?;
                bincode::serialize(storage)
            },
        );
        
        self.deserializers.insert(
            type_name.to_string(),
            |bytes| {
                let storage: ComponentStorage<T> = bincode::deserialize(bytes)?;
                Ok((TypeId::of::<T>(), Box::new(storage)))
            },
        );
    }

    pub fn get_type_name(&self, type_id: &TypeId) -> Option<&str> {
        self.type_names.get(type_id).map(|s| s.as_str())
    }

    pub fn serialize_storage(
        &self,
        type_id: &TypeId,
        storage: &dyn std::any::Any,
    ) -> Result<Vec<u8>, Box<bincode::ErrorKind>> {
        self.serializers
            .get(type_id)
            .ok_or_else(|| {
                Box::new(bincode::ErrorKind::Custom(format!("Unknown component type: {:?}", type_id)))
            })
            .and_then(|serialize_fn| serialize_fn(storage))
    }


    pub fn deserialize_storage(
        &self,
        type_name: &str,
        bytes: &[u8],
    ) -> Result<(TypeId, Box<dyn AnyStorage>), Box<bincode::ErrorKind>> {
        self.deserializers
            .get(type_name)
            .ok_or_else(|| {
                Box::new(bincode::ErrorKind::Custom(format!("Unknown component type: {}", type_name)))
            })
            .and_then(|deserialize_fn| deserialize_fn(bytes))
    }
}

static REGISTRY: LazyLock<Mutex<ComponentRegistry>> = LazyLock::new(|| Mutex::new(ComponentRegistry::new()));

pub fn register_component<T: Component>(type_name: &str) {
    REGISTRY.lock().unwrap().register::<T>(type_name);
}

pub fn get_type_name(type_id: &TypeId) -> Option<String> {
    REGISTRY.lock().unwrap().get_type_name(&type_id).map(|s| s.to_string())
}

pub fn serialize_storage(
    type_id: &TypeId,
    storage: &dyn std::any::Any,
) -> Result<Vec<u8>, Box<bincode::ErrorKind>> {
    REGISTRY.lock().unwrap().serialize_storage(type_id, storage)
}

pub fn deserialize_storage(
    type_name: &str,
    bytes: &[u8],
) -> Result<(TypeId, Box<dyn AnyStorage>), Box<bincode::ErrorKind>> {
    REGISTRY.lock().unwrap().deserialize_storage(type_name, bytes)
}
