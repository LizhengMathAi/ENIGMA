"""Instantiate the pinned MS-SWIFT recipe and serialize just the inputs of a short replay."""
from restore import CACHE,sha,REV,REPO
from pathlib import Path
import torch,os,sys,json,urllib.request,importlib.metadata as md,inspect,platform,subprocess
from swift.llm import TrainArguments,get_model_tokenizer,get_template
from swift.llm.dataset.dataset.llm import SelfCognitionPreprocessor
from swift.trainers import Seq2SeqTrainer
from transformers import Trainer
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
DATA={
 'self.jsonl':('https://huggingface.co/datasets/modelscope/self-cognition/resolve/0b09b83ed0acf72bb26a10a0466623fa74047d6d/self-cognition.jsonl',23839,'038e9137d47a24b64046b6486a24c2edf7f7955e2dc5bc62088945c478961bca'),
 'mix-prefix.jsonl':('https://www.modelscope.cn/datasets/swift/Qwen3-SFT-Mixin/resolve/e587cae71fc7084ab93dccbc37d0056df3569543/qwen3_32b_distill_1k.jsonl',1068041,'8d26b01673814bff24c04c559fb58a5dc211ed6971013ffb0c93e3a6dfb1e1e8')}
def args(mode):
    assert mode in ('lora','full')
    return TrainArguments(model=str(CACHE/'model'),model_type='qwen3',train_type=mode,
        dataset=['swift/Qwen3-SFT-Mixin#2000','swift/self-cognition:qwen3#600'],
        torch_dtype='bfloat16',num_train_epochs=1,per_device_train_batch_size=1,
        per_device_eval_batch_size=1,learning_rate=1e-4,lora_rank=8,lora_alpha=32,
        target_modules=['all-linear'],gradient_accumulation_steps=16,eval_steps=50,
        save_steps=50,save_total_limit=2,logging_steps=5,max_length=2048,
        output_dir=str(CACHE/'swift-run'),warmup_ratio=0.05,dataloader_num_workers=4,
        model_author=['swift'],model_name=['swift-robot'],report_to=['none'])
def write(p,data):
    with p.open('x') as f: json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    env=dict(python=platform.python_version(),packages={k:md.version(k) for k in
        ['torch','transformers','ms-swift','accelerate','peft','datasets','modelscope','trl','triton','huggingface_hub','tokenizers','safetensors']},
        cuda=torch.version.cuda,devices=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,driver_version','--format=csv'],text=True).splitlines(),
        sources={k.__name__:sha(Path(inspect.getfile(k))) for k in [TrainArguments,Trainer,Seq2SeqTrainer,SelfCognitionPreprocessor]},
        data=DATA,revision=REV,repo=REPO,model_config=sha(CACHE/'model/config.json'),tokenizer=sha(CACHE/'model/tokenizer.json'))
    for mode in ('full','lora'):
        a=args(mode)
        env[mode]={k:getattr(a,k) for k in ('model_type template train_type bf16 optim adam_beta1 adam_beta2 adam_epsilon max_grad_norm gradient_accumulation_steps gradient_checkpointing gradient_checkpointing_kwargs weight_decay lr_scheduler_type lora_dropout loss_scale lora_dtype lora_bias tuner_backend seed learning_rate num_train_epochs warmup_ratio max_length per_device_train_batch_size lora_alpha lora_rank target_modules dataset').split()}
        assert a.training_args.optim.value=='adamw_torch' and a.training_args.get_warmup_steps(163)==9
    _,tok=get_model_tokenizer(str(CACHE/'model'),model_type='qwen3',load_model=False)
    t=a.get_template(tok)
    t.set_mode('train')
    pre=SelfCognitionPreprocessor(query_suffix=' /no_think',response_prefix='<think>\n\n</think>\n\n')
    pre.set_name_author(a.model_name*2,a.model_author*2)
    data={}
    for file,(url,n,h) in DATA.items():
        path=CACHE/file
        if not path.exists():
            with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':f'bytes=0-{n-1}'}),timeout=120) as r:
                path.write_bytes(r.read(n))
        assert sha(path)==h
        for j,line in enumerate(path.read_text().splitlines()):
            row=json.loads(line)
            if file.startswith('self'):
                row=pre.preprocess(row)
                key='S'+str(j)
            else: key='M'+str(j)
            try: r=t.encode({'messages':row['messages']})
            except Exception as e:
                if type(e).__name__!='MaxLengthError':raise
                continue
            ids=r['input_ids']; y=r['labels']
            assert len(ids)==len(y)<=2048 and y[0]==-100 and y[-1]!=-100 and r.get('loss_scale') is None
            inp={'labels':torch.tensor([y])}
            Seq2SeqTrainer.prepare_logits_to_keep(SimpleNamespace(template=t),inp)
            keep=torch.where(inp['logits_to_keep'])[0].tolist()
            assert keep==[i-1 for i,k in enumerate(y) if k!=-100]+[len(y)-1]
            assert inp['labels'].tolist()==[[-100]+[k for k in y if k!=-100]]
            data[key]={'ids':ids,'labels':y}
    for prefix in ('S','M'):
        print(prefix,sorted([(len(r['ids']),k) for k,r in data.items() if k.startswith(prefix)])[:24])
    write(out/'inputs.json',data)
    write(out/'environment.json',env)
if __name__=='__main__': prepare(Path(sys.argv[1]))
