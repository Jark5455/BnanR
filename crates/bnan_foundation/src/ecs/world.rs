use std::any::TypeId;
use std::collections::HashMap;

use serde::{Serialize, Deserialize, Serializer, Deserializer};
use serde::ser::SerializeMap;
use serde::de::{MapAccess, Visitor};

use crate::ecs::component::Component;
use crate::ecs::entity::{Entity, EntityAllocator};
use crate::ecs::storage::{AnyStorage, ComponentStorage};
use crate::ecs::registry;

pub struct World {
    entities: EntityAllocator,
    storages: HashMap<TypeId, Box<dyn AnyStorage>>,
}

impl World {
    pub fn new() -> Self {
        Self {
            entities: EntityAllocator::new(),
            storages: HashMap::new(),
        }
    }

    pub fn spawn(&mut self) -> Entity {
        self.entities.allocate()
    }

    pub fn despawn(&mut self, entity: Entity) -> bool {
        if !self.entities.is_alive(entity) {
            return false;
        }

        let index = entity.index();
        for storage in self.storages.values_mut() {
            storage.remove(index);
        }

        self.entities.deallocate(entity)
    }

    pub fn is_alive(&self, entity: Entity) -> bool {
        self.entities.is_alive(entity)
    }
    
    pub fn entity_count(&self) -> u32 {
        self.entities.next_id()
    }
    
    pub fn iter_entities(&self) -> impl Iterator<Item = Entity> + '_ {
        (0..self.entities.next_id()).filter_map(move |id| {
            let entity = Entity::new(id, self.entities.generation(id));
            if self.entities.is_alive(entity) {
                Some(entity)
            } else {
                None
            }
        })
    }
    
    pub fn iter_entities_mut(&self) -> Vec<Entity> {
        (0..self.entities.next_id()).filter_map(|id| {
            let entity = Entity::new(id, self.entities.generation(id));
            if self.entities.is_alive(entity) {
                Some(entity)
            } else {
                None
            }
        }).collect()
    }
    
    pub fn get_entity(&self, id: u32) -> Option<Entity> {
        let entity = Entity::new(id, self.entities.generation(id));
        if self.entities.is_alive(entity) {
            Some(entity)
        } else {
            None
        }
    }

    pub fn insert<T: Component>(&mut self, entity: Entity, component: T) -> Option<T> {
        if !self.entities.is_alive(entity) {
            return None;
        }

        let storage = self.get_or_create_storage::<T>();
        storage.insert(entity.index(), component)
    }

    pub fn remove<T: Component>(&mut self, entity: Entity) -> Option<T> {
        if !self.entities.is_alive(entity) {
            return None;
        }

        self.get_storage_mut::<T>()
            .and_then(|storage| storage.remove(entity.index()))
    }

    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        if !self.entities.is_alive(entity) {
            return None;
        }

        

        self.get_storage::<T>()
            .and_then(|storage| storage.get(entity.index()))
    }

    pub fn get_mut<T: Component>(&mut self, entity: Entity) -> Option<&mut T> {
        if !self.entities.is_alive(entity) {
            return None;
        }

        self.get_storage_mut::<T>()
            .and_then(|storage| storage.get_mut(entity.index()))
    }

    pub fn has<T: Component>(&self, entity: Entity) -> bool {
        if !self.entities.is_alive(entity) {
            return false;
        }

        self.get_storage::<T>()
            .map(|storage| storage.contains(entity.index()))
            .unwrap_or(false)
    }

    fn get_or_create_storage<T: Component>(&mut self) -> &mut ComponentStorage<T> {
        let type_id = TypeId::of::<T>();

        if !self.storages.contains_key(&type_id) {
            self.storages
                .insert(type_id, Box::new(ComponentStorage::<T>::new()));
        }

        self.storages
            .get_mut(&type_id)
            .unwrap()
            .as_any_mut()
            .downcast_mut::<ComponentStorage<T>>()
            .unwrap()
    }

    pub fn get_storage<T: Component>(&self) -> Option<&ComponentStorage<T>> {
        self.storages
            .get(&TypeId::of::<T>())
            .and_then(|storage| storage.as_any().downcast_ref::<ComponentStorage<T>>())
    }

    pub fn get_storage_mut<T: Component>(&mut self) -> Option<&mut ComponentStorage<T>> {
        self.storages
            .get_mut(&TypeId::of::<T>())
            .and_then(|storage| storage.as_any_mut().downcast_mut::<ComponentStorage<T>>())
    }
    
    pub fn query<T: Component>(&self) -> crate::ecs::query::Query<'_, T> {
        crate::ecs::query::Query::new(self)
    }
    
    pub fn query_mut<T: Component>(&mut self) -> crate::ecs::query::QueryMut<'_, T> {
        crate::ecs::query::QueryMut::new(self)
    }
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl Serialize for World {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        use serde::ser::Error;
        
        let mut map = serializer.serialize_map(Some(2))?;
        
        map.serialize_entry("entities", &self.entities)?;
        
        let mut storages_map: HashMap<String, Vec<u8>> = HashMap::new();
        for (type_id, storage) in &self.storages {
            if let Some(type_name) = registry::get_type_name(type_id) {
                // Serialize the storage to binary using the registry
                match registry::serialize_storage(type_id, storage.as_any()) {
                    Ok(bytes) => {
                        storages_map.insert(type_name, bytes);
                    }
                    Err(e) => {
                        return Err(S::Error::custom(format!("Failed to serialize storage: {:?}", e)));
                    }
                }
            }
        }
        map.serialize_entry("storages", &storages_map)?;
        
        map.end()
    }
}

impl<'de> Deserialize<'de> for World {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        use serde::de::Error;
        
        struct WorldVisitor;
        
        impl<'de> Visitor<'de> for WorldVisitor {
            type Value = World;
            
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("struct World")
            }
            
            fn visit_map<A>(self, mut map: A) -> Result<World, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut entities: Option<EntityAllocator> = None;
                let mut storages_map: Option<HashMap<String, Vec<u8>>> = None;
                
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "entities" => {
                            entities = Some(map.next_value()?);
                        }
                        "storages" => {
                            storages_map = Some(map.next_value()?);
                        }
                        _ => {
                            let _: serde::de::IgnoredAny = map.next_value()?;
                        }
                    }
                }
                
                let entities = entities.ok_or_else(|| A::Error::missing_field("entities"))?;
                let storages_map = storages_map.unwrap_or_default();
                
                let mut storages: HashMap<TypeId, Box<dyn AnyStorage>> = HashMap::new();
                for (type_name, bytes) in storages_map {
                    match registry::deserialize_storage(&type_name, &bytes) {
                        Ok((type_id, storage)) => {
                            storages.insert(type_id, storage);
                        }
                        Err(e) => {
                            eprintln!("Warning: Failed to deserialize storage for {}: {:?}", type_name, e);
                        }
                    }
                }
                
                Ok(World { entities, storages })
            }
        }
        
        deserializer.deserialize_map(WorldVisitor)
    }
}
