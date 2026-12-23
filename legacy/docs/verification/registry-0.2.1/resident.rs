use staged_math::{prelude::*, kernel::{KernelUpdate, KernelInputs, KernelOutputs, PreparedKernel}};
fn main() -> Result<()> {
 let context=ExecutionContext::cpu()?;
 let mut source=Scalar::declare()?;source.with_initializer(real!(2))?;
 let mut destination=Scalar::declare()?;destination.with_initializer(zeros())?;
 let mut kernel=KernelUpdate::declare("registry-only resident addition")?;
 let input=kernel.read(&source);let output=kernel.write_result_to(&mut destination);
 kernel.require_same_representation(&input,&output)?;
 let effect=kernel.with_implementation(move |binding| {
  if !binding.argument(&input)?.has_representation::<f32>() { return Err(Error::new(ErrorKind::Representation,"registry probe requires f32")); }
  let input=input.clone();let output=output.clone();
  Ok(PreparedKernel::new(move |_| {
   let input=input.clone();let output=output.clone();
   Ok(move |inputs:&KernelInputs<'_>,outputs:&mut KernelOutputs<'_>| {
    let value=inputs.read::<f32>(&input)?.get(0)?;
    outputs.write(&output,|result:&mut [f32]| { result[0]=value+3.0;Ok(()) })
   })
  }))
 })?;
 let nodes=Axis::with_labels(["left","right"])?;
 let mut graph=NeighborGraph::declare(nodes.clone(),[["left","right"]])?;graph.with_initializer(real!([0.5]))?;
 let mut selected=Tensor::declare([nodes.clone()])?;selected.with_initializer(vec![true,false])?;
 let mut sums=Tensor::declare([nodes])?;sums.with_initializer(zeros())?;
 let sum=(&graph).selected_neighborhood_summation(&selected).write_result_to(&mut sums)?;
 let negate=(&mut selected).logical_negation().write_result_to(ThisObject)?;
 let prepared=UpdatePlan::ordered((effect,sum,negate)).prepare(&context)?;
 let mut run=prepared.instantiate()?;run.execute()?;
 assert_eq!(run.observe(&destination)?.native_value::<f32>()?,5.0);
 assert_eq!(run.observe(&sums)?.native_values::<f32>()?,&[0.0,0.5]);
 let bytes=serde_json::to_vec(&run.checkpoint("registry-model:v1")?).unwrap();
 let checkpoint=serde_json::from_slice(&bytes).unwrap();
 let mut restored=prepared.instantiate_from_checkpoint(&checkpoint,"registry-model:v1")?;
 restored.execute()?;
 assert_eq!(restored.observe(&sums)?.native_values::<f32>()?,&[0.5,0.0]);
 assert_eq!(restored.completed_steps(),2);
 Ok(())
}
