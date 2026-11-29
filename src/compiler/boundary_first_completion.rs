//! First-segment completion observations; never a quotient of reset states.
use glrmask_lexer::__private::automata::lexer::{Lexer,tokenizer::{Tokenizer,TokenizerStateSet},observation::ByteRows};
use glrmask_terminal_dwa::__private::terminal_dwa::scope::BoundaryAnalysisScope;
use glrmask_vocab::Vocab;
use rustc_hash::FxHashMap;
#[derive(Debug)]pub(crate) struct FirstRefinement{pub original_to_rep:Vec<u32>,pub representatives:Vec<bool>,pub before:usize,pub after:usize,pub steps:usize,pub prefixes:usize,pub signature_cells:usize}

pub(crate) fn prepare(tok:&Tokenizer,vocab:&Vocab,scope:&BoundaryAnalysisScope,flat:&ByteRows)->Option<FirstRefinement>{
 const MAX_STEPS:usize=16_000_000;const MAX_CELLS:usize=4_000_000;
 let n=tok.num_states()as usize;
 if !scope.require_crossing()||n==0||n>200_000||tok.has_virtual_residual_runtime()
  ||vocab.is_empty()||vocab.len()>4096||vocab.entries_map().values().any(<[u8]>::is_empty)
  ||scope.initial_states().keep_raw().len()!=n||flat.num_states()!=n {return None;}
 // Count distinct byte prefixes before preparing the shared radix tree.
 // A compressed edge represents all its intermediate byte positions, not
 // only its endpoint: an intermediate finalizer is a possible first cut.
 if vocab.entries_map().values().any(|w|w.len()>=65536){return None;}
 let lexical=vocab.lexical_vocabulary();
 let mut prefixes=1usize;let mut previous:&[u8]=&[];
 for word in lexical.ordered_token_bytes.iter(){
  let common=previous.iter().zip(word.iter()).take_while(|(a,b)|a==b).count();
  prefixes=prefixes.checked_add(word.len()-common)?;if prefixes>65536{return None;}
  previous=word;
 }
 let trie=lexical.trie();
 let mut outputs=FxHashMap::<Vec<u32>,u32>::default();outputs.insert(vec![],0);
 let mut raw_outputs=vec![u32::MAX;n];let mut classes=FxHashMap::<Vec<(u32,u32)>,u32>::default();
 let mut original_to_rep=(0..n as u32).collect::<Vec<_>>();let mut representatives=vec![false;n];let mut before=0;let mut after=0;let mut steps=0usize;let mut signature_cells=0usize;
 let observe=|states:&[u32],outputs:&mut FxHashMap<Vec<u32>,u32>,raw_outputs:&mut[u32]|->Option<u32>{
  if states.len()==1&&raw_outputs[states[0]as usize]!=u32::MAX{return Some(raw_outputs[states[0]as usize]);}
  let mut labels=states.iter().flat_map(|q|tok.matched_terminals_iter(*q)).collect::<Vec<_>>();labels.sort_unstable();labels.dedup();
  let id=if let Some(&id)=outputs.get(&labels){id}else{if outputs.len()>=65536{return None;}let id=outputs.len()as u32;outputs.insert(labels,id);id};
  if states.len()==1{raw_outputs[states[0]as usize]=id;}Some(id)
 };
 for(q,&keep)in scope.initial_states().keep_raw().iter().enumerate(){if !keep{continue;}before+=1;
  let closure=tok.singleton_epsilon_closure(q as u32);
  // A first partial terminal owned elsewhere would itself constitute a
  // crossing. Preserve that source individually rather than erase its future.
  let pure=closure.iter().all(|q|tok.matched_terminals_iter(*q).chain(tok.possible_future_terminals_iter(*q)).all(|t|scope.ownership().owner_of_terminal(t)==Some(scope.start_component())));
  if !pure{representatives[q]=true;after+=1;continue;}
  let initial:TokenizerStateSet=closure.iter().copied().collect();
  let mut signature=Vec::new();
  let output=observe(&initial,&mut outputs,&mut raw_outputs)?;
  if output!=0{signature.push((0,output));}
  let mut stack=vec![(trie.root(),initial)];
  while let Some((node,frontier))=stack.pop(){
   for (edge,child) in node.iter_children().rev(){
    let mut states=TokenizerStateSet::new();
    for (offset,&byte) in edge.iter().enumerate(){
     let source_states=if offset==0{&frontier}else{&states};
     steps=steps.checked_add(source_states.len())?;if steps>MAX_STEPS{return None;}
     states=match source_states.as_slice(){
      &[source] if !tok.state_has_epsilon_transitions(source)=>{
       let target=flat.trans(source as usize,byte as usize);
       if target==u32::MAX{TokenizerStateSet::new()}
       else if tok.state_has_epsilon_transitions(target){tok.singleton_epsilon_closure(target).iter().copied().collect()}
       else{TokenizerStateSet::from_buf([target])}
      },
      _=>tok.step_all(source_states,byte),
     };
     if states.is_empty(){break;}
     let output=observe(&states,&mut outputs,&mut raw_outputs)?;
     // There are at most 65536 prefixes including the root, hence both
     // the radix-node ID and the positive edge offset fit in 16 bits.
     if output!=0{signature.push(((child.index()<<16)|(offset as u32+1),output));}
    }
    if !states.is_empty(){stack.push((child,states));}
   }
  }
  // Exact byte-prefix coordinates (including compressed-edge interiors),
  // not residual IDs. Full keys are compared on hash hits.
  signature.sort_unstable();signature_cells=signature_cells.checked_add(signature.len())?;if signature_cells>MAX_CELLS{return None;}
  let rep=if let Some(&r)=classes.get(&signature){r}else{let r=q as u32;classes.insert(signature,r);representatives[q]=true;after+=1;r};original_to_rep[q]=rep;
 }
 Some(FirstRefinement{original_to_rep,representatives,before,after,steps,prefixes,signature_cells})
}

#[cfg(test)]mod tests{
 use super::*;use std::sync::Arc;
 use glrmask_terminal_dwa::__private::terminal_dwa::scope::ImmediateComponentId;
 use glrmask_lexer::__private::automata::lexer::{ast::{bytes,choice,plus},compile::{build_regex_monolithic,build_regex_partitioned}};
 use glrmask_terminal_dwa::__private::terminal_dwa::scope::{InitialStateDomain,BoundaryOwnership};
 #[test]fn every_equated_seed_has_identical_completion_trace(){
  let exprs=vec![choice(vec![bytes(b"abcd"),bytes(b"xycd"),bytes(b"abd")]),plus(bytes(b" ")),plus(choice(vec![bytes(b"a"),bytes(b"ab")]))];
  let mut random=22u64;let mut next=||{random=random.wrapping_mul(6364136223846793005).wrapping_add(1);(random>>32)as usize};let mut merged=0;
  for partitioned in [false,true]{let tok=if partitioned{build_regex_partitioned(&exprs,&[0,1,2])}else{build_regex_monolithic(&exprs)}.into_tokenizer(3,None);let flat=ByteRows::from_tokenizer(&tok);
   for case in 0..128{let mut words=vec![b"cd!".to_vec(),b"d".to_vec(),b" !".to_vec()];for _ in 0..10{let len=1+next()%5;words.push((0..len).map(|_|b"abcdxy !"[next()%8]).collect());}let vocab=Vocab::from_entries_unchecked(words.iter().enumerate().map(|(i,w)|(i as u32,w.clone())).collect());
    let mut seeds=(0..tok.num_states()).map(|_|next()%3!=0).collect::<Vec<_>>();seeds[0]=true;
    let scope=BoundaryAnalysisScope::new(InitialStateDomain::from_mask(seeds.len(),seeds.clone()).unwrap(),tok.deterministic_reset_states().into_vec(),Arc::new(BoundaryOwnership::flat(&[0],3).unwrap()),ImmediateComponentId(0),true,None).unwrap();let p=prepare(&tok,&vocab,&scope,&flat).unwrap();merged+=p.before-p.after;
    for(q,&keep)in seeds.iter().enumerate(){if !keep{continue}let r=p.original_to_rep[q];assert!(p.representatives[r as usize]);for w in &words{for end in 0..=w.len(){let(a,ma)=tok.execute_summary_from_state(&w[..end],q as u32);let(b,mb)=tok.execute_summary_from_state(&w[..end],r);assert_eq!(ma,mb,"case{case} q{q} r{r} {w:?}");let _=(a,b);}}}
   }
  }assert!(merged>0);
 }
}
