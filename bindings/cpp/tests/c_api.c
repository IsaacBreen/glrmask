#include <glrmask.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"C ABI check failed at line %d: %s; %s\n",__LINE__,#x,glrmask_error_message());return 1;}}while(0)
static int viable_outcome(glrmask_state* state, uint32_t outcome) {
    bool terminated=0, accepting=0;
    return glrmask_state_is_terminated(state,&terminated)==GLRMASK_OK
        && glrmask_state_is_accepting(state,&accepting)==GLRMASK_OK
        && outcome == (uint32_t)!(terminated && !accepting);
}
int main(void) {
    bool allowed=0;
    glrmask_vocab* vocab=NULL;glrmask_grammar* grammar=NULL;glrmask_constraint* constraint=NULL;glrmask_state* state=NULL;
    const uint8_t a[]={'a'};const glrmask_vocab_entry entries[]={{0,a,1},{31,a,1}};
    CHECK(glrmask_abi_version()==GLRMASK_ABI_VERSION);CHECK(strcmp(glrmask_version(),GLRMASK_TEST_EXPECTED_VERSION)==0);
    CHECK(GLRMASK_OK==0);CHECK(GLRMASK_ERROR_SYNTAX==1);CHECK(GLRMASK_ERROR_INVALID_INPUT==2);CHECK(GLRMASK_ERROR_COMPILATION==3);CHECK(GLRMASK_ERROR_RESOURCE_LIMIT==4);
    CHECK(GLRMASK_ERROR_STRATEGY_UNSUPPORTED==5);CHECK(GLRMASK_ERROR_SERIALIZATION==6);CHECK(GLRMASK_ERROR_VOCAB_MISMATCH==7);CHECK(GLRMASK_ERROR_BUFFER_TOO_SMALL==8);CHECK(GLRMASK_ERROR_INTERNAL==9);CHECK(GLRMASK_ERROR_UNBOUND_EXTERN==10);
    CHECK(GLRMASK_MASK_STRATEGY_AUTO==0);CHECK(GLRMASK_MASK_STRATEGY_FAST_COMPILE==1);CHECK(GLRMASK_MASK_STRATEGY_FAST_MASKS==2);
    CHECK(GLRMASK_EXTERN_TOKEN==0);CHECK(GLRMASK_EXTERN_GRAMMAR==1);
    CHECK(GLRMASK_PART_GRAMMAR==0);CHECK(GLRMASK_PART_MODULE==1);CHECK(GLRMASK_PART_EXPR==2);CHECK(GLRMASK_PART_TOKEN_SET==3);CHECK(GLRMASK_PART_CONSTRAINT==4);
    CHECK(glrmask_vocab_new(NULL,1,&vocab)==GLRMASK_ERROR_INVALID_INPUT);CHECK(vocab==NULL);
    CHECK(glrmask_vocab_new(entries,2,&vocab)==GLRMASK_OK);
    {
        const char* rejected[]={"start: <[1]>","start: <[1,3-8]>","start: <[]>","start: <[^0]>","start: <[*]>","start: @token(7)"};
        for (size_t i=0;i<sizeof(rejected)/sizeof(rejected[0]);i++){
            CHECK(glrmask_grammar_from_lark(rejected[i],strlen(rejected[i]),&grammar)==GLRMASK_ERROR_SYNTAX);
            CHECK(grammar==NULL);
            CHECK(strstr(glrmask_error_message(),"token IDs can't appear in grammar source")!=NULL);
        }
    }
    const char source[]="start: \"a\"";
    CHECK(glrmask_grammar_from_lark(source,strlen(source),&grammar)==GLRMASK_OK);
    glrmask_compile_options options; CHECK(glrmask_compile_options_init(&options,sizeof(options))==GLRMASK_OK);
    CHECK(options.mask_strategy==GLRMASK_MASK_STRATEGY_AUTO);
    CHECK(options.reserved[0]==0 && options.reserved[1]==0 && options.reserved[2]==0);
    {
        glrmask_compile_options wrong; CHECK(glrmask_compile_options_init(&wrong,sizeof(wrong))==GLRMASK_OK);
        wrong.reserved[1]=1;
        CHECK(glrmask_grammar_compile(grammar,vocab,&wrong,&constraint)==GLRMASK_ERROR_INVALID_INPUT);
        CHECK(strcmp(glrmask_error_message(),"reserved compile-options fields must be zero")==0);
    }
    {
        /* Unknown strategy codes are rejected, not silently reinterpreted. */
        for (uint32_t old=3;old<=4;old++){
            glrmask_compile_options wrong; CHECK(glrmask_compile_options_init(&wrong,sizeof(wrong))==GLRMASK_OK);
            wrong.mask_strategy=old;
            CHECK(glrmask_grammar_compile(grammar,vocab,&wrong,&constraint)==GLRMASK_ERROR_INVALID_INPUT && constraint==NULL);
        }
        const uint32_t modes[]={GLRMASK_MASK_STRATEGY_AUTO,GLRMASK_MASK_STRATEGY_FAST_COMPILE,GLRMASK_MASK_STRATEGY_FAST_MASKS};
        for(size_t i=0;i<3;i++){
            glrmask_compile_options requested; CHECK(glrmask_compile_options_init(&requested,sizeof(requested))==GLRMASK_OK);
            requested.mask_strategy=modes[i];
            CHECK(glrmask_grammar_compile(grammar,vocab,&requested,&constraint)==GLRMASK_OK);
            size_t n=0,m=0;glrmask_state* probe=NULL;uint32_t words[2]={0xffffffff,0xffffffff};
            CHECK(glrmask_constraint_memory_size(constraint,&n)==GLRMASK_OK && n>1000);
            CHECK(glrmask_constraint_memory_size(NULL,&n)==GLRMASK_ERROR_INVALID_INPUT && n==0);
            CHECK(glrmask_constraint_mask_bit_len(constraint,&n)==GLRMASK_OK && n==32);
            CHECK(glrmask_constraint_start(constraint,&probe)==GLRMASK_OK);
            CHECK(glrmask_state_mask_bit_len(probe,&m)==GLRMASK_OK && n==m);
            CHECK(glrmask_state_fill_mask(probe,words,(n+31)/32)==GLRMASK_OK && words[0]==0x80000001);
            CHECK(glrmask_state_fill_mask(probe,words,0)==GLRMASK_ERROR_BUFFER_TOO_SMALL);
            CHECK(glrmask_state_fill_mask(probe,words,2)==GLRMASK_OK && words[1]==0);
            glrmask_bytes* forced=NULL;const uint8_t* data=NULL;size_t count=0;
            CHECK(glrmask_state_forced_bytes(probe,&forced)==GLRMASK_OK);
            CHECK(glrmask_bytes_data(forced,&data,&count)==GLRMASK_OK && count==1 && data[0]=='a');
            CHECK(glrmask_state_fill_mask(probe,words,2)==GLRMASK_OK && words[0]==0x80000001 && words[1]==0);
            CHECK(glrmask_state_commit_bytes(probe,data,count,&allowed)==GLRMASK_OK && allowed==1);glrmask_bytes_free(forced);forced=NULL;
            CHECK(glrmask_state_forced_bytes(probe,&forced)==GLRMASK_OK);
            CHECK(glrmask_bytes_data(forced,&data,&count)==GLRMASK_OK && count==0);
            glrmask_bytes_free(forced);
            glrmask_state_free(probe);
            for(size_t rejection=0;rejection<3;rejection++){
                bool terminated=0,accepting=0;
                CHECK(glrmask_constraint_start(constraint,&probe)==GLRMASK_OK);
                CHECK(glrmask_state_is_terminated(probe,&terminated)==GLRMASK_OK && terminated==0);
                if(rejection==0){CHECK(glrmask_state_commit_token(probe,1,&allowed)==GLRMASK_OK && allowed==0);}
                else if(rejection==1){CHECK(glrmask_state_commit_token(probe,65,&allowed)==GLRMASK_OK && allowed==0);}
                else{CHECK(glrmask_state_commit_bytes(probe,(const uint8_t*)"z",1,&allowed)==GLRMASK_OK && allowed==0);}
                CHECK(glrmask_state_is_terminated(probe,&terminated)==GLRMASK_OK && terminated==1);
                CHECK(glrmask_state_is_accepting(probe,&accepting)==GLRMASK_OK && accepting==0);
                CHECK(glrmask_state_fill_mask(probe,words,2)==GLRMASK_OK && words[0]==0 && words[1]==0);
                CHECK(glrmask_state_forced_bytes(probe,&forced)==GLRMASK_OK);
                CHECK(glrmask_bytes_data(forced,&data,&count)==GLRMASK_OK && count==0);
                glrmask_bytes_free(forced); forced=NULL;
                CHECK(glrmask_state_commit_token(probe,0,&allowed)==GLRMASK_OK && allowed==0);
                glrmask_state_free(probe);
            }
            for(size_t prefix=0;prefix<3;prefix++) {
                const char* prefixes[]={"","a","z"};
                for(size_t j=0;j<3;j++){
                    const uint32_t ids[]={0,31,UINT32_MAX};
                    CHECK(glrmask_constraint_start(constraint,&probe)==GLRMASK_OK);
                    CHECK(glrmask_state_commit_bytes(probe,(const uint8_t*)prefixes[prefix],strlen(prefixes[prefix]),&allowed)==GLRMASK_OK);
                    CHECK(viable_outcome(probe,allowed));
                    CHECK(glrmask_state_commit_token(probe,ids[j],&allowed)==GLRMASK_OK);
                    CHECK(viable_outcome(probe,allowed));
                    CHECK(glrmask_state_commit_bytes(probe,NULL,0,&allowed)==GLRMASK_OK);
                    CHECK(viable_outcome(probe,allowed));
                    glrmask_state_free(probe);
                }
            }
            glrmask_constraint_free(constraint);constraint=NULL;
        }
    }
    {
        const char src[]="extern token T start root nt root=T";
        glrmask_grammar* eg=NULL;glrmask_module* em=NULL;glrmask_token_set* ts=NULL;
        glrmask_constraint* ec=NULL;glrmask_state* es=NULL;
        CHECK(glrmask_grammar_from_glrm(src,strlen(src),&eg)==GLRMASK_OK);
        CHECK(glrmask_module_new(eg,&em)==GLRMASK_OK);
        CHECK(glrmask_token_set_new(NULL,0,&ts)==GLRMASK_OK);
        CHECK(glrmask_module_bind_token_set(em,"T",1,ts)==GLRMASK_OK);
        CHECK(glrmask_module_compile(em,vocab,NULL,&ec)==GLRMASK_OK);
        CHECK(glrmask_constraint_start(ec,&es)==GLRMASK_OK);
        CHECK(glrmask_state_commit_bytes(es,NULL,0,&allowed)==GLRMASK_OK && allowed==0);
        CHECK(viable_outcome(es,allowed));
        CHECK(glrmask_state_commit_token(es,0,&allowed)==GLRMASK_OK && allowed==0);
        CHECK(viable_outcome(es,allowed));
        CHECK(glrmask_state_commit_bytes(es,a,1,&allowed)==GLRMASK_OK && allowed==0);
        CHECK(viable_outcome(es,allowed));
        glrmask_state_free(es);glrmask_constraint_free(ec);glrmask_token_set_free(ts);
        glrmask_module_free(em);glrmask_grammar_free(eg);
    }
    {
        struct old_options { size_t struct_size; uint32_t mask_strategy, reserved; };
        struct { struct old_options opts; uint64_t guard; } old;
        memset(&old,0xff,sizeof(old));
        CHECK(glrmask_compile_options_init((glrmask_compile_options*)&old.opts,sizeof(old.opts))==GLRMASK_OK);
        CHECK(old.opts.struct_size==sizeof(old.opts) && old.opts.mask_strategy==0 && old.opts.reserved==0);
        CHECK(old.guard==UINT64_MAX);
        CHECK(glrmask_grammar_compile(grammar,vocab,(const glrmask_compile_options*)&old.opts,&constraint)==GLRMASK_OK);
        glrmask_constraint_free(constraint); constraint=NULL;
        CHECK(glrmask_compile_options_init(NULL,sizeof(options))==GLRMASK_ERROR_INVALID_INPUT);
    }
    {
        const char nasty_text[]="start: R\nR: /(a|b)*a(a|b){24}/"; glrmask_grammar* nasty=NULL;
        glrmask_compile_options limits; CHECK(glrmask_compile_options_init(&limits,sizeof(limits))==GLRMASK_OK);
        CHECK(limits.memory_limit==0 && limits.time_limit_ms==0);
        CHECK(glrmask_grammar_from_lark(nasty_text,strlen(nasty_text),&nasty)==GLRMASK_OK);
        limits.memory_limit=64u<<20;
        CHECK(glrmask_grammar_compile(nasty,vocab,&limits,&constraint)==GLRMASK_ERROR_RESOURCE_LIMIT && constraint==NULL);
        CHECK(!strcmp(glrmask_error_message(),"resource limit exceeded: the build reached memory_limit (64 MiB) while building the lexer"));
        limits.memory_limit=0; limits.time_limit_ms=50;
        CHECK(glrmask_grammar_compile(nasty,vocab,&limits,&constraint)==GLRMASK_ERROR_RESOURCE_LIMIT && constraint==NULL);
        /* How far a build gets in this time depends on the machine. */
        CHECK(strstr(glrmask_error_message(),"resource limit exceeded: the build reached time_limit (50 ms) while ")==glrmask_error_message());
        glrmask_grammar_free(nasty);
    }
    {
        struct { glrmask_compile_options opts; uint64_t trailing; } future;
        CHECK(glrmask_compile_options_init(&future.opts,sizeof(future))==GLRMASK_OK);
        CHECK(glrmask_grammar_compile(grammar,vocab,&future.opts,&constraint)==GLRMASK_OK);
        glrmask_constraint_free(constraint);constraint=NULL;
        future.trailing=1;
        CHECK(glrmask_grammar_compile(grammar,vocab,&future.opts,&constraint)==GLRMASK_ERROR_INVALID_INPUT && constraint==NULL);

        CHECK(strlen(glrmask_error_message())>0);
        allowed=true; CHECK(glrmask_state_commit_token(NULL,0,&allowed)==GLRMASK_ERROR_INVALID_INPUT && allowed==0);

        CHECK(glrmask_abi_version()==GLRMASK_ABI_VERSION);
        CHECK(!strlen(glrmask_error_message()));
        size_t zero=99;
        CHECK(glrmask_constraint_mask_bit_len(NULL,&zero)==GLRMASK_ERROR_INVALID_INPUT && zero==0);
    }
    options.struct_size=0;
    CHECK(glrmask_grammar_compile(grammar,vocab,&options,&constraint)==GLRMASK_ERROR_INVALID_INPUT);CHECK(constraint==NULL);
    CHECK(glrmask_grammar_compile(grammar,vocab,NULL,&constraint)==GLRMASK_OK);
    /* Canonical Module/Expr handles own snapshots across source destruction. */
    glrmask_module *module=NULL,*loaded=NULL;glrmask_expr* expr=NULL;glrmask_bytes* saved=NULL;
    CHECK(glrmask_module_new(grammar,&module)==GLRMASK_OK);
    {
        glrmask_constraint* sentinel=(glrmask_constraint*)(uintptr_t)1;
        glrmask_externs* ext=(glrmask_externs*)(uintptr_t)1;
        CHECK(glrmask_module_compile(NULL,vocab,NULL,&sentinel)==GLRMASK_ERROR_INVALID_INPUT && sentinel==NULL);
        CHECK(glrmask_grammar_externs(NULL,&ext)==GLRMASK_ERROR_INVALID_INPUT && ext==NULL);
        ext=(glrmask_externs*)(uintptr_t)1;
        CHECK(glrmask_module_externs(NULL,&ext)==GLRMASK_ERROR_INVALID_INPUT && ext==NULL);
        ext=(glrmask_externs*)(uintptr_t)1;
        CHECK(glrmask_module_unbound_externs(NULL,&ext)==GLRMASK_ERROR_INVALID_INPUT && ext==NULL);
        const char open[]="start s extern grammar child nt s = child";
        glrmask_grammar* open_g=NULL; glrmask_module* open_m=NULL;
        CHECK(glrmask_grammar_from_glrm(open,strlen(open),&open_g)==GLRMASK_OK);
        CHECK(glrmask_module_new(open_g,&open_m)==GLRMASK_OK);
        sentinel=(glrmask_constraint*)(uintptr_t)1;
        CHECK(glrmask_module_compile(open_m,vocab,NULL,&sentinel)!=GLRMASK_OK && sentinel==NULL);
        glrmask_module_free(open_m); glrmask_grammar_free(open_g);
    }
    glrmask_compile_options module_options; CHECK(glrmask_compile_options_init(&module_options,sizeof(module_options))==GLRMASK_OK);
    module_options.mask_strategy=GLRMASK_MASK_STRATEGY_FAST_MASKS;
    CHECK(glrmask_module_precompile(module,vocab,&module_options)==GLRMASK_OK);
    {
        const uint8_t z[]={'z'}; const glrmask_vocab_entry wrong_entries[]={{0,z,1}};
        glrmask_vocab* wrong=NULL; glrmask_constraint* bad=NULL;
        CHECK(glrmask_vocab_new(wrong_entries,1,&wrong)==GLRMASK_OK);
        CHECK(glrmask_module_precompile(module,wrong,&module_options)==GLRMASK_ERROR_VOCAB_MISMATCH);
        CHECK(strstr(glrmask_error_message(),"vocabular")!=NULL);
        CHECK(glrmask_module_compile(module,wrong,&module_options,&bad)==GLRMASK_ERROR_VOCAB_MISMATCH && bad==NULL);
        CHECK(strstr(glrmask_error_message(),"vocabular")!=NULL);
        glrmask_vocab_free(wrong);
    }
    CHECK(glrmask_module_bind_token_set(module,"missing",7,NULL)!=GLRMASK_OK);
    CHECK(glrmask_module_save(module,&saved)==GLRMASK_OK);
    const uint8_t* artifact=NULL;size_t artifact_len=0;CHECK(glrmask_bytes_data(saved,&artifact,&artifact_len)==GLRMASK_OK);
    CHECK(glrmask_module_load(artifact,artifact_len,vocab,&loaded)==GLRMASK_OK);
    glrmask_bytes_free(saved);glrmask_module_free(module);
    const glrmask_expr_part part={1,loaded};CHECK(glrmask_expr_choice(&part,1,&expr)==GLRMASK_OK);
    {
        const char open[]="start s extern grammar item nt s = item";
        glrmask_grammar* parent=NULL; glrmask_module* outer=NULL; glrmask_expr* nested=NULL;
        CHECK(glrmask_grammar_from_glrm(open,strlen(open),&parent)==GLRMASK_OK);
        const glrmask_expr_part inner={GLRMASK_PART_EXPR,expr};
        CHECK(glrmask_expr_sequence(&inner,1,&nested)==GLRMASK_OK);
        glrmask_expr* cases[]={expr,nested};
        for (size_t i=0;i<2;i++) {
            glrmask_grammar* bad=(glrmask_grammar*)(uintptr_t)1;
            CHECK(glrmask_grammar_from_expr(cases[i],&bad)==GLRMASK_ERROR_INVALID_INPUT && bad==NULL);
            CHECK(strcmp(glrmask_error_message(),"a Grammar expression cannot contain a Module")==0);
            CHECK(glrmask_module_new(parent,&outer)==GLRMASK_OK);
            CHECK(glrmask_module_bind_expr(outer,"item",4,cases[i])==GLRMASK_OK);
            glrmask_module_free(outer);
        }
        glrmask_expr_free(nested);
        const uint32_t id=5; glrmask_token_set* tokens=NULL; glrmask_expr* leaf=NULL;
        CHECK(glrmask_token_set_new(&id,1,&tokens)==GLRMASK_OK);
        const glrmask_expr_part token_part={GLRMASK_PART_TOKEN_SET,tokens};
        CHECK(glrmask_expr_sequence(&token_part,1,&leaf)==GLRMASK_OK);
        glrmask_grammar* bad=NULL;
        CHECK(glrmask_grammar_from_expr(leaf,&bad)==GLRMASK_ERROR_INVALID_INPUT && bad==NULL);
        CHECK(glrmask_module_new(parent,&outer)==GLRMASK_OK);
        CHECK(glrmask_module_bind_expr(outer,"item",4,leaf)==GLRMASK_OK);
        glrmask_module_free(outer);glrmask_expr_free(leaf);glrmask_token_set_free(tokens);
        glrmask_grammar_free(parent);
    }
    glrmask_expr_free(expr);
    {
        const char src[]="start s extern grammar item nt s = item";
        glrmask_grammar* parent=NULL; glrmask_module* direct=NULL; glrmask_module* wrapped=NULL;
        glrmask_constraint* a=NULL; glrmask_constraint* b=NULL; glrmask_expr* e=NULL;
        glrmask_state* sa=NULL; glrmask_state* sb=NULL;
        CHECK(glrmask_grammar_from_glrm(src,strlen(src),&parent)==GLRMASK_OK);
        CHECK(glrmask_module_new(parent,&direct)==GLRMASK_OK);
        CHECK(glrmask_module_new(parent,&wrapped)==GLRMASK_OK);
        const glrmask_expr_part part={GLRMASK_PART_CONSTRAINT,constraint};
        CHECK(glrmask_expr_sequence(&part,1,&e)==GLRMASK_OK);
        CHECK(glrmask_module_bind_constraint(direct,"item",4,constraint)==GLRMASK_OK);
        CHECK(glrmask_module_bind_expr(wrapped,"item",4,e)==GLRMASK_OK);
        CHECK(glrmask_module_compile(direct,vocab,NULL,&a)==GLRMASK_OK);
        CHECK(glrmask_module_compile(wrapped,vocab,NULL,&b)==GLRMASK_OK);
        CHECK(glrmask_constraint_start(a,&sa)==GLRMASK_OK && glrmask_constraint_start(b,&sb)==GLRMASK_OK);
        uint32_t ma[1],mb[1]; bool va=false,vb=false;
        CHECK(glrmask_state_fill_mask(sa,ma,1)==GLRMASK_OK && glrmask_state_fill_mask(sb,mb,1)==GLRMASK_OK);
        CHECK(ma[0]==mb[0] && (ma[0]&1));
        CHECK(glrmask_state_commit_token(sa,0,&va)==GLRMASK_OK && glrmask_state_commit_token(sb,0,&vb)==GLRMASK_OK && va && vb);
        CHECK(glrmask_state_is_accepting(sa,&va)==GLRMASK_OK && glrmask_state_is_accepting(sb,&vb)==GLRMASK_OK && va && vb);
        glrmask_state_free(sa);glrmask_state_free(sb);glrmask_constraint_free(a);glrmask_constraint_free(b);
        glrmask_expr_free(e);glrmask_module_free(direct);glrmask_module_free(wrapped);glrmask_grammar_free(parent);
    }
    {
        const char* host="extern grammar T start root nt root=T";
        const char* thost="extern token T start root nt root=T";
        glrmask_grammar *h=NULL,*t=NULL;glrmask_module* leaf=NULL;
        glrmask_token_set* tokens=NULL;glrmask_expr* literal=NULL;
        uint32_t token=0;
        CHECK(glrmask_grammar_from_glrm(host,strlen(host),&h)==GLRMASK_OK);
        CHECK(glrmask_grammar_from_glrm(thost,strlen(thost),&t)==GLRMASK_OK);
        CHECK(glrmask_module_new(grammar,&leaf)==GLRMASK_OK);
        CHECK(glrmask_token_set_new(&token,1,&tokens)==GLRMASK_OK);
        CHECK(glrmask_expr_literal((const uint8_t*)"a",1,&literal)==GLRMASK_OK);
        const glrmask_expr_part values[]={{GLRMASK_PART_GRAMMAR,grammar},{GLRMASK_PART_MODULE,leaf},
            {GLRMASK_PART_CONSTRAINT,constraint},{GLRMASK_PART_TOKEN_SET,tokens},{GLRMASK_PART_EXPR,literal}};
        for(size_t i=0;i<5;i++){
            glrmask_module *a=NULL,*b=NULL;glrmask_expr* e=NULL;
            glrmask_constraint *ca=NULL,*cb=NULL;glrmask_state *sa=NULL,*sb=NULL;
            CHECK(glrmask_module_new(i==3?t:h,&a)==GLRMASK_OK);
            CHECK(glrmask_module_new(i==3?t:h,&b)==GLRMASK_OK);
            switch(i){
                case 0: CHECK(glrmask_module_bind_grammar(a,"T",1,grammar)==GLRMASK_OK);break;
                case 1: CHECK(glrmask_module_bind_module(a,"T",1,leaf)==GLRMASK_OK);break;
                case 2: CHECK(glrmask_module_bind_constraint(a,"T",1,constraint)==GLRMASK_OK);break;
                case 3: CHECK(glrmask_module_bind_token_set(a,"T",1,tokens)==GLRMASK_OK);break;
                case 4: CHECK(glrmask_module_bind_expr(a,"T",1,literal)==GLRMASK_OK);break;
            }
            CHECK(glrmask_expr_choice(&values[i],1,&e)==GLRMASK_OK);
            if(i%2) { glrmask_module_free(b); b=NULL; CHECK(glrmask_module_from_expr(e,&b)==GLRMASK_OK); }
            else CHECK(glrmask_module_bind_expr(b,"T",1,e)==GLRMASK_OK);
            CHECK(glrmask_module_compile(a,vocab,NULL,&ca)==GLRMASK_OK);
            CHECK(glrmask_module_compile(b,vocab,NULL,&cb)==GLRMASK_OK);
            CHECK(glrmask_constraint_start(ca,&sa)==GLRMASK_OK && glrmask_constraint_start(cb,&sb)==GLRMASK_OK);
            uint32_t ma=0,mb=0;bool aa=false,bb=false;
            CHECK(glrmask_state_fill_mask(sa,&ma,1)==GLRMASK_OK && glrmask_state_fill_mask(sb,&mb,1)==GLRMASK_OK);
            CHECK(ma==mb && (ma&1));
            CHECK(glrmask_state_commit_token(sa,0,&aa)==GLRMASK_OK && glrmask_state_commit_token(sb,0,&bb)==GLRMASK_OK && aa && bb);
            CHECK(glrmask_state_is_accepting(sa,&aa)==GLRMASK_OK && glrmask_state_is_accepting(sb,&bb)==GLRMASK_OK && aa && bb);
            glrmask_state_free(sa);glrmask_state_free(sb);glrmask_constraint_free(ca);glrmask_constraint_free(cb);
            glrmask_expr_free(e);glrmask_module_free(a);glrmask_module_free(b);
        }
        glrmask_grammar_free(h);glrmask_grammar_free(t);glrmask_module_free(leaf);glrmask_token_set_free(tokens);glrmask_expr_free(literal);
    }
    glrmask_expr* literal=NULL;CHECK(glrmask_expr_literal((const uint8_t*)"x",1,&literal)==GLRMASK_OK);glrmask_expr_free(literal);
    glrmask_constraint* canonical=NULL;CHECK(glrmask_module_compile(loaded,vocab,NULL,&canonical)==GLRMASK_OK);
    glrmask_module_free(loaded);glrmask_constraint_free(canonical);
    CHECK(glrmask_constraint_start(constraint,&state)==GLRMASK_OK);
    glrmask_constraint_free(constraint);glrmask_grammar_free(grammar);glrmask_vocab_free(vocab);
    uint32_t words[3]={123,123,123};
    CHECK(glrmask_state_fill_mask(state,words,0)==GLRMASK_ERROR_BUFFER_TOO_SMALL);CHECK(words[0]==123);
    CHECK(glrmask_state_fill_mask(state,(uint32_t*)((uint8_t*)words+1),1)==GLRMASK_ERROR_INVALID_INPUT);
    CHECK(glrmask_state_fill_mask(state,NULL,1)==GLRMASK_ERROR_INVALID_INPUT);
    CHECK(glrmask_state_fill_mask(state,words,3)==GLRMASK_OK);
    CHECK(words[0]==(UINT32_C(1)|UINT32_C(0x80000000)) && words[1]==0 && words[2]==0);
    bool terminated=0;
    CHECK(glrmask_state_is_terminated(state,&terminated)==GLRMASK_OK);CHECK(terminated==0);
    CHECK(glrmask_state_commit_token(state,31,&allowed)==GLRMASK_OK && allowed==1);
    bool accepting=0;CHECK(glrmask_state_is_accepting(state,&accepting)==GLRMASK_OK);CHECK(accepting==1);
    CHECK(glrmask_state_is_terminated(state,&terminated)==GLRMASK_OK);CHECK(terminated==1);
    glrmask_state* copy=NULL;CHECK(glrmask_state_clone(state,&copy)==GLRMASK_OK);
    glrmask_state_free(state);CHECK(glrmask_state_is_accepting(copy,&accepting)==GLRMASK_OK && accepting==1);
    CHECK(glrmask_state_is_terminated(copy,&terminated)==GLRMASK_OK && terminated==1);
    allowed=true; CHECK(glrmask_state_commit_token(NULL,0,&allowed)==GLRMASK_ERROR_INVALID_INPUT && allowed==0);CHECK(strlen(glrmask_error_message())>0);
    CHECK(glrmask_state_commit_token(copy,0,&allowed)==GLRMASK_OK && allowed==0);CHECK(strlen(glrmask_error_message())==0);
    allowed=true; CHECK(glrmask_state_commit_bytes(NULL,NULL,0,&allowed)==GLRMASK_ERROR_INVALID_INPUT && allowed==0);CHECK(strlen(glrmask_error_message())>0);
    glrmask_state_free(copy);glrmask_state_free(NULL);
    const char bad_utf8[]={(char)255};grammar=(glrmask_grammar*)(uintptr_t)1;
    CHECK(glrmask_grammar_from_lark(bad_utf8,1,&grammar)==GLRMASK_ERROR_INVALID_INPUT);CHECK(grammar==NULL);
    CHECK(glrmask_constraint_load(NULL,1,NULL,&constraint)==GLRMASK_ERROR_INVALID_INPUT);CHECK(constraint==NULL);
    const uint8_t* invalid_data=(const uint8_t*)(uintptr_t)1; size_t invalid_len=123;
    CHECK(glrmask_bytes_data(NULL,&invalid_data,&invalid_len)==GLRMASK_ERROR_INVALID_INPUT);
    CHECK(invalid_data==NULL && invalid_len==0);
    {
        const size_t lengths[]={0,33,63,64};
        for (size_t i=0;i<4;i++){
            size_t n=lengths[i],w=(n+31)/32,cn=99,sn=99;
            glrmask_vocab_entry e={(uint32_t)(n?n-1:0),a,1};
            CHECK(glrmask_vocab_new(n?&e:NULL,n?1:0,&vocab)==GLRMASK_OK);
            CHECK(glrmask_grammar_from_lark(source,strlen(source),&grammar)==GLRMASK_OK);
            CHECK(glrmask_grammar_compile(grammar,vocab,NULL,&constraint)==GLRMASK_OK);
            CHECK(glrmask_constraint_mask_bit_len(constraint,&cn)==GLRMASK_OK && cn==n);
            CHECK(glrmask_constraint_start(constraint,&state)==GLRMASK_OK);
            CHECK(glrmask_state_mask_bit_len(state,&sn)==GLRMASK_OK && sn==n);
            uint32_t out[4]={123,123,123,123};
            if(w){CHECK(glrmask_state_fill_mask(state,out,w-1)==GLRMASK_ERROR_BUFFER_TOO_SMALL);CHECK(out[0]==123);}
            CHECK(glrmask_state_fill_mask(state,out,w)==GLRMASK_OK);
            if(n) CHECK(out[(n-1)/32] & (UINT32_C(1)<<((n-1)%32)));
            CHECK(glrmask_state_fill_mask(state,out,w+2)==GLRMASK_OK);
            CHECK(out[w]==0 && out[w+1]==0);
            if(n){CHECK(glrmask_state_commit_token(state,(uint32_t)(n-1),&allowed)==GLRMASK_OK && allowed==1);CHECK(glrmask_state_fill_mask(state,out,w)==GLRMASK_OK);for(size_t j=0;j<w;j++)CHECK(out[j]==0);}
            glrmask_state_free(state);glrmask_constraint_free(constraint);glrmask_grammar_free(grammar);glrmask_vocab_free(vocab);
        }
    }
    {
        /* Cross-binding error category table */
        glrmask_vocab *v1=NULL, *v2=NULL;
        const glrmask_vocab_entry e1={0,(const uint8_t*)"a",1}, e2={0,(const uint8_t*)"z",1};
        CHECK(glrmask_vocab_new(&e1,1,&v1)==GLRMASK_OK);
        CHECK(glrmask_vocab_new(&e2,1,&v2)==GLRMASK_OK);

        glrmask_grammar *bad_g=NULL;
        const char *syn="start s nt s = )";
        CHECK(glrmask_grammar_from_glrm(syn,strlen(syn),&bad_g)==GLRMASK_ERROR_SYNTAX && bad_g==NULL);

        const char *ext_src="start s extern token E nt s = E";
        glrmask_grammar *ext_g=NULL; glrmask_module *ext_m=NULL; glrmask_token_set *ts=NULL;
        uint32_t zero_id=0;
        CHECK(glrmask_grammar_from_glrm(ext_src,strlen(ext_src),&ext_g)==GLRMASK_OK);
        CHECK(glrmask_module_new(ext_g,&ext_m)==GLRMASK_OK);
        CHECK(glrmask_token_set_new(&zero_id,1,&ts)==GLRMASK_OK);
        CHECK(glrmask_module_bind_token_set(ext_m,"missing",7,ts)==GLRMASK_ERROR_INVALID_INPUT);
        glrmask_token_set_free(ts); glrmask_module_free(ext_m); glrmask_grammar_free(ext_g);

        glrmask_expr *expr=NULL;
        CHECK(glrmask_expr_literal((const uint8_t*)"a",1,&expr)==GLRMASK_OK);
        for(int i=0;i<70;i++){
            glrmask_expr *next=NULL;
            glrmask_expr_part op={GLRMASK_PART_EXPR,expr};
            CHECK(glrmask_expr_sequence(&op,1,&next)==GLRMASK_OK);
            glrmask_expr_free(expr); expr=next;
        }
        CHECK(glrmask_grammar_from_expr(expr,&bad_g)==GLRMASK_ERROR_RESOURCE_LIMIT && bad_g==NULL);
        glrmask_expr_free(expr);

        glrmask_module *bad_m=NULL;
        CHECK(glrmask_module_load((const uint8_t*)"bad",3,NULL,&bad_m)==GLRMASK_ERROR_SERIALIZATION && bad_m==NULL);

        const char *simple_lark="start: \"a\"";
        glrmask_grammar *sg=NULL; glrmask_module *sm=NULL; glrmask_constraint *sc=NULL; glrmask_state *ss=NULL;
        CHECK(glrmask_grammar_from_lark(simple_lark,strlen(simple_lark),&sg)==GLRMASK_OK);
        CHECK(glrmask_module_new(sg,&sm)==GLRMASK_OK);
        CHECK(glrmask_module_precompile(sm,v1,NULL)==GLRMASK_OK);
        CHECK(glrmask_module_compile(sm,v2,NULL,&sc)==GLRMASK_ERROR_VOCAB_MISMATCH && sc==NULL);
        CHECK(glrmask_module_compile(sm,v1,NULL,&sc)==GLRMASK_OK);
        CHECK(glrmask_constraint_start(sc,&ss)==GLRMASK_OK);
        uint32_t word=0;
        CHECK(glrmask_state_fill_mask(ss,&word,0)==GLRMASK_ERROR_BUFFER_TOO_SMALL);
        glrmask_state_free(ss); glrmask_constraint_free(sc); glrmask_module_free(sm); glrmask_grammar_free(sg);
        glrmask_vocab_free(v2); glrmask_vocab_free(v1);
    }
    puts("C ABI regression checks passed");return 0;
}
