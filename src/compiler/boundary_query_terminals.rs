//! Independent direct-reset-alignment oracle for the shared query action.
mod tests{
    use crate::automata::lexer::tokenizer::Lexer;
    use crate::Vocab;
    use crate::compiler::boundary_query_view::query_support;
    use crate::automata::lexer::{ast::{bytes,choice,plus},compile::build_regex_partitioned};
    #[test]
    fn query_terminals_cover_direct_independent_reset_alignment_scans(){
        let expressions=vec![bytes(b"abc"),plus(bytes(b"q")),choice(vec![bytes(b"!z"),bytes(b"!x")]),bytes(b"unobservable")];
        let tok=build_regex_partitioned(&expressions,&[0,1,2,3]).into_tokenizer(4,None);
        let seeds=(0..tok.num_states()).map(|q|tok.possible_future_terminals_iter(q).any(|t|t==0)).collect::<Vec<_>>();
        let vocab=Vocab::from_entries_unchecked(vec![(0,b"bc!".to_vec()),(1,b"bc!zq".to_vec()),(2,b"bq".to_vec()),(99,b"bc!".to_vec())]);
        let (keep,_)=query_support(&tok,&vocab,&seeds,None).unwrap();let mut expected=vec![false;4];
        for word in vocab.entries_map().values(){
            for cut in 0..word.len(){
                let mut current=tok.deterministic_reset_states().into_vec();
                if cut==0{current.extend(seeds.iter().enumerate().filter_map(|(q,&yes)|yes.then_some(q as u32)));}
                for (index,&byte) in word.iter().enumerate().skip(cut){
                    current=tok.step_all(&current,byte).into_vec();for &q in &current{
                        for t in tok.matched_terminals_iter(q){expected[t as usize]=true;}
                        if index+1==word.len(){for t in tok.possible_future_terminals_iter(q){expected[t as usize]=true;}}
                    }
                }
            }
        }
        assert_eq!(keep,expected);assert!(!keep[3]);
    }
}
