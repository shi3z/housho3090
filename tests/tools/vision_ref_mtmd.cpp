// Reference for native_vision_check: encodes an image with the vision projector of llama.cpp (libmtmd) and writes the
// float32 embeddings (and, through the eval callback, the residual stream of every layer as dump_layer_out-N.bin).
// Not part of the build: it needs a llama.cpp checkout with mtmd. L=<llama.cpp>; g++ -std=c++17 vision_ref_mtmd.cpp -I$L/include
// -I$L/ggml/include -I$L/tools/mtmd -I$L/common -I$L/vendor -L$L/build/bin -lmtmd -lllama -lggml -lggml-base
// ./a.out model.gguf mmproj.gguf image.jpg out.bin (REF_CPU=1: on the CPU). The projector
// file of the official release names its type "muse-glimmer-1.5"; older libmtmd builds know it as "muse-glimmer".

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cstdio>
#include <vector>
#include <cstring>
#include <string>
#include "ggml-backend.h"
static bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    std::string n = t->name;
    bool want = n=="after_posemb"||n=="after_sp_perm"||n=="pre_ln"||n.rfind("layer_out-",0)==0||n.rfind("attn_out-",0)==0||n.rfind("Qcur_pos-",0)==0||n.rfind("Vcur-",0)==0||n.rfind("layer_inp_normed-",0)==0;
    if (n.find("-")!=std::string::npos) { int il = atoi(n.substr(n.rfind('-')+1).c_str()); if (n.rfind("layer_out-",0)!=0) want=false; }
    if (ask) return want;
    if (!want) return true;
    size_t nb = ggml_nbytes(t);
    std::vector<char> buf(nb);
    ggml_backend_tensor_get(t, buf.data(), 0, nb);
    std::string fn = "dump_" + n + ".bin";
    FILE*f=fopen(fn.c_str(),"wb"); fwrite(buf.data(),1,nb,f); fclose(f);
    fprintf(stderr,"dump %s type %d ne %ld %ld %ld\n", n.c_str(), (int)t->type, (long)t->ne[0], (long)t->ne[1], (long)t->ne[2]);
    return true;
}
int main(int argc,char**argv){
    // ref <model.gguf> <mmproj> <image> <out.bin> [max_tokens]
    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if(!m){fprintf(stderr,"model\n");return 1;}
    mtmd_context_params cp = mtmd_context_params_default();
    cp.cb_eval = cb_eval; cp.use_gpu = getenv("REF_CPU") == nullptr; cp.n_threads = 16; cp.warmup=false;
    if(argc>5) cp.image_max_tokens = atoi(argv[5]);
    mtmd_context * c = mtmd_init_from_file(argv[2], m, cp);
    if(!c){fprintf(stderr,"mmproj\n");return 1;}
    auto w = mtmd_helper_bitmap_init_from_file(c, argv[3], false, mtmd_helper_init_opt_default());
    mtmd_bitmap * bmp = w.bitmap;
    if(!bmp){fprintf(stderr,"image\n");return 1;}
    mtmd_input_text t; std::string txt = std::string("x ") + mtmd_default_marker() + " y"; t.text=txt.c_str(); t.text_len=txt.size(); t.add_special=false; t.parse_special=true;
    mtmd_input_chunks * ch = mtmd_input_chunks_init();
    const mtmd_bitmap * bs[1] = {bmp};
    int r = mtmd_tokenize(c, ch, &t, bs, 1);
    fprintf(stderr,"tokenize=%d chunks=%zu\n", r, mtmd_input_chunks_size(ch));
    for(size_t i=0;i<mtmd_input_chunks_size(ch);i++){
        auto * k = mtmd_input_chunks_get(ch,i);
        int ty = mtmd_input_chunk_get_type(k);
        size_t n = mtmd_input_chunk_get_n_tokens(k);
        fprintf(stderr,"chunk %zu type %d n_tokens %zu\n", i, ty, n);
        if(ty==0){ size_t nt; auto * tk = mtmd_input_chunk_get_tokens_text(k,&nt); for(size_t j=0;j<nt;j++) fprintf(stderr," %d",tk[j]); fprintf(stderr,"\n"); }
        if(ty==1){
            int e = mtmd_encode_chunk(c,k); fprintf(stderr,"encode=%d\n",e);
            int nembd = 6656;
            FILE*f=fopen(argv[4],"wb"); fwrite(mtmd_get_output_embd(c),4,(size_t)n*nembd,f); fclose(f);
            fprintf(stderr,"n_embd %d wrote %zu rows\n", nembd, n);
        }
    }
    return 0;
}
