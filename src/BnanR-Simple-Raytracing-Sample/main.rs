mod simple_system;

use anyhow::Result;
use BnanR::render::context::Context;

use crate::simple_system::SimpleSystem;

fn main() -> Result<()> {
    let mut ctx = Context::new(800, 600)?;
    let system = SimpleSystem::new(&mut ctx)?;
    ctx.add_pass(SimpleSystem::trace_pass(system));
    ctx.add_pass(SimpleSystem::present_pass(system));
    ctx.run()
}
