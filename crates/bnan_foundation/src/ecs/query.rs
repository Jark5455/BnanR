use std::marker::PhantomData;
use crate::ecs::component::Component;
use crate::ecs::entity::Entity;
use crate::ecs::world::World;

pub struct QueryMut<'a, T: Component> {
    world: &'a mut World,
    current_id: u32,
    max_id: u32,
    _marker: PhantomData<T>,
}

impl<'a, T: Component> QueryMut<'a, T> {
    pub fn new(world: &'a mut World) -> Self {
        let max_id = world.entity_count();
        Self {
            world,
            current_id: 0,
            max_id,
            _marker: PhantomData,
        }
    }
}

impl<'a, T: Component> Iterator for QueryMut<'a, T> {
    type Item = (Entity, &'a mut T);
    
    fn next(&mut self) -> Option<Self::Item> {
        while self.current_id < self.max_id {
            let id = self.current_id;
            self.current_id += 1;
            
            if let Some(entity) = self.world.get_entity(id) {
                if self.world.has::<T>(entity) {
                    // The lifetime 'a ensures the world lives long enough.
                    // We use unsafe to extend the lifetime since we know the world outlives the iterator.
                    let storage = self.world.get_storage_mut::<T>()?;
                    let component = storage.get_mut(entity.index())?;
                    
                    // Extend lifetime - safe because world is borrowed for 'a
                    let component: &'a mut T = unsafe { &mut *(component as *mut T) };
                    return Some((entity, component));
                }
            }
        }
        None
    }
}

pub struct Query<'a, T: Component> {
    world: &'a World,
    current_id: u32,
    max_id: u32,
    _marker: PhantomData<T>,
}

impl<'a, T: Component> Query<'a, T> {
    pub fn new(world: &'a World) -> Self {
        let max_id = world.entity_count();
        Self {
            world,
            current_id: 0,
            max_id,
            _marker: PhantomData,
        }
    }
}

impl<'a, T: Component> Iterator for Query<'a, T> {
    type Item = (Entity, &'a T);
    
    fn next(&mut self) -> Option<Self::Item> {
        while self.current_id < self.max_id {
            let id = self.current_id;
            self.current_id += 1;
            
            if let Some(entity) = self.world.get_entity(id) {
                if let Some(component) = self.world.get::<T>(entity) {
                    return Some((entity, component));
                }
            }
        }
        None
    }
}
