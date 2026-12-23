# %% [markdown]
# # 工地安全檢查 CNN：Construction-PPE 實際訓練與電子圍籬
#
# 本作業使用使用者提供的 **construction-ppe.zip**，不改用其他安全帽資料集。
# 流程：驗證原始 ZIP → 解析 YOLO 標註 → 頭部二分類 → 三層 CNN 基準 → ResNet18 CNN 遷移學習 → 獨立測試 → 四種警報畫面 → 下載回傳資料。
#
# **操作**：Colab 選 T4 GPU → 全部執行 → 在上傳提示選擇原始 construction-ppe.zip。
# **完成後回傳**：最後下載的 `Construction-PPE_Colab_執行結果.zip`，以及「檔案 → 下載 → 下載 .ipynb」取得的含執行輸出筆記本；收到實際結果後再完成正式 PDF 報告。
# 模型比較只使用驗證集；測試集不參與訓練、選模或門檻調整。
# 分類準確率以資料集提供的 helmet/no_helmet 框為輸入；人員框來自資料集 Person 標註，圍籬是人工設定的示範區域。不是自動人員偵測或即時追蹤系統。
#
# 資料版本以 ZIP 與解壓內容 SHA-256 及內含 data.yaml 為準：0=helmet、6=Person、7=no_helmet。允許內容完全相同的重新壓縮版本；若選錯檔案，會顯示原因並重新要求上傳。網站新版不會自動取代本次指定資料。

# %% [markdown]
# ## 1. Colab 環境與原始 ZIP 上傳

# %%
import sys, os, subprocess, importlib.util, json, hashlib, zipfile, time, platform, random
from pathlib import Path
from datetime import datetime, timezone
assert importlib.util.find_spec('google.colab'), '本繳交版本請在 Google Colab 執行'
for module,package in [('yaml','pyyaml'),('cv2','opencv-python-headless'),('matplotlib','matplotlib')]:
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',package])
import numpy as np, torch, torchvision, yaml, cv2
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from google.colab import files
from IPython.display import display, Image as DisplayImage, HTML
ROOT=Path('/content/construction_ppe_assignment'); ROOT.mkdir(exist_ok=True)
RUN_ID=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
R=ROOT/'runs'/RUN_ID; R.mkdir(parents=True,exist_ok=True)
ZIP=Path('/content/construction-ppe.zip')
EXPECTED_SHA='bef8dcb599aa4e9d9f5e602cb6fa7143d3c84d7f6a0ff40463d7f2a4c2632ccc'
EXPECTED_CONTENT_SHA='7be7945027f260fe347fcf2afa1062f61ed39dfdcb77aeb12697ce6324b04d37'
def inspect_dataset_zip(path):
    from pathlib import PurePosixPath
    if not zipfile.is_zipfile(path): raise ValueError('這不是有效的 ZIP 壓縮檔')
    with path.open('rb') as f: archive_sha=hashlib.file_digest(f,'sha256').hexdigest()
    with zipfile.ZipFile(path) as z:
        infos=[i for i in z.infolist() if not i.is_dir()]
        configs=[i.filename for i in infos if PurePosixPath(i.filename).name=='data.yaml']
        if len(configs)!=1:
            raise ValueError('找不到唯一的 data.yaml；可能選到程式碼包或成果包，而非資料集')
        prefix=configs[0][:-len('data.yaml')]
        members=sorted((i.filename[len(prefix):],i) for i in infos if i.filename.startswith(prefix))
        names=[name for name,_ in members]
        if len(set(names))!=len(names): raise ValueError('ZIP 含重複檔案路徑')
        for name in names:
            if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:
                raise ValueError('ZIP 含不合法的檔案路徑')
        for split in ['train','val','test']:
            for folder in ['images','labels']:
                if not any(name.startswith(f'{folder}/{split}/') for name in names):
                    raise ValueError(f'缺少 {folder}/{split}；不是本次指定的 train/val/test 資料版本')
        h=hashlib.sha256()
        for name,info in members:
            with z.open(info) as f: digest=hashlib.file_digest(f,'sha256').digest()
            h.update(name.encode('utf-8')+bytes([0])+digest+bytes([10]))
        content_sha=h.hexdigest()
        if content_sha!=EXPECTED_CONTENT_SHA:
            raise ValueError(f'ZIP 內容與指定資料集不同。實際大小 {path.stat().st_size:,} bytes；ZIP SHA-256={archive_sha}。請選擇本機 1102 資料夾中的 construction-ppe.zip（178,415,813 bytes）')
    return {'zip_sha256':archive_sha,'dataset_content_sha256':content_sha,
            'reference_archive_match':archive_sha==EXPECTED_SHA,'prefix':prefix,'file_count':len(members)}

# 若上次選錯檔案，直接重新選取；不必刪檔，也不會沿用錯誤 ZIP。
while True:
    if ZIP.exists():
        try:
            ZIP_INFO=inspect_dataset_zip(ZIP)
            break
        except (ValueError,zipfile.BadZipFile,RuntimeError) as exc:
            print(f'資料檔未通過驗證：{ZIP.name} ({ZIP.stat().st_size:,} bytes)',flush=True)
            print(str(exc),flush=True)
    print('請選取 1102 資料夾的 construction-ppe.zip（約 178 MB），不要選程式碼準備包或成果包。',flush=True)
    uploaded=files.upload()
    candidates=[Path(name) for name in uploaded if name.lower().endswith('.zip')]
    assert len(candidates)==1, '請只上傳一個資料集 ZIP；若取消上傳，可重新執行本格'
    ZIP=candidates[0]
    del uploaded
ZIP_SHA=ZIP_INFO['zip_sha256']
print('PASS: 指定資料集內容驗證通過。實際 ZIP SHA-256：'+ZIP_SHA,flush=True)
if not ZIP_INFO['reference_archive_match']:
    print('ZIP 封裝雜湊不同，但所有資料檔內容完全相同，接受此重新壓縮版本。',flush=True)
SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(2)
torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert device.type=='cuda', '請先在執行階段類型選擇 T4 GPU'
ENV={'execution_platform':'Google Colab','start_utc':datetime.now(timezone.utc).isoformat(),
     'python':sys.version,'torch':torch.__version__,'torchvision':torchvision.__version__,
    'platform':platform.platform(),'gpu':torch.cuda.get_device_name(0),'seed':SEED,'zip_sha256':ZIP_SHA,'run_id':RUN_ID,
    'dataset_content_sha256':ZIP_INFO['dataset_content_sha256'],'reference_archive_match':ZIP_INFO['reference_archive_match'],
    'uploaded_zip_name':ZIP.name,'uploaded_zip_bytes':ZIP.stat().st_size}
def save_json(name,obj): (R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
save_json('environment.json',ENV)
print(json.dumps(ENV,ensure_ascii=False,indent=2),flush=True)
EXTRACT=ROOT/'datasets'/ZIP_SHA; EXTRACT.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(ZIP) as z:
    for entry in z.infolist():
        assert (EXTRACT/entry.filename).resolve().is_relative_to(EXTRACT.resolve())
    z.extractall(EXTRACT)
DATA=EXTRACT/ZIP_INFO['prefix']
cfg=yaml.safe_load((DATA/'data.yaml').read_text())
assert cfg['names'][0]=='helmet' and cfg['names'][6]=='Person' and cfg['names'][7]=='no_helmet'
save_json('dataset_yaml.json',cfg)
print('PASS: 使用指定 ZIP；標籤 0=helmet, 6=Person, 7=no_helmet')


# %% [markdown]
# ## 2. 標註解析、資料稽核與裁切
# 保留 ZIP 原有 train/val/test。以原圖 RGB SHA-256 及 dHash 漢明距離 ≤4 分組；跨集合相近圖優先保留 test，其次 val，移除較低優先集合的同組影像。此規則在訓練前固定，不讀取模型結果。
# 只用與影像同名的 YOLO 標註；記錄孤立標註。helmet→1、no_helmet→0，其餘類別不當成負例。框轉為像素並限制於影像內；只移除無效或小於 4×4 的框。裁切向外加 15% 邊界，統一 letterbox 為 128×128。

# %%
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
def read_image(p):
    with Image.open(p) as im:
        im=im.convert('RGB'); w,h=im.size
        a=np.asarray(im.resize((9,8)).convert('L'))
        dh=int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]).tobytes(),'big')
        digest=hashlib.sha256(f'{w}x{h}:'.encode()+im.tobytes()).hexdigest()
    lp=DATA/'labels'/p.parent.name/(p.stem+'.txt')
    obs=[]
    if lp.exists():
        for j,line in enumerate(lp.read_text().splitlines()):
            if not line.strip(): continue
            v=list(map(float,line.split()))
            assert len(v)==5 and all(math.isfinite(x) for x in v) and v[0].is_integer() and int(v[0]) in cfg['names'], f'無效 YOLO 標註：{lp}:{j+1}'
            cls=int(v[0]); cx,cy,bw,bh=v[1:]
            box=[max(0,math.floor((cx-bw/2)*w)),max(0,math.floor((cy-bh/2)*h)),
                 min(w,math.ceil((cx+bw/2)*w)),min(h,math.ceil((cy+bh/2)*h))]
            obs.append({'object_index':j,'class_id':cls,'bbox':box})
    return {'path':str(p),'image':p.name,'split':p.parent.name,'width':w,'height':h,
            'sha256':digest,'dhash':dh,'objects':obs,'label_exists':lp.exists()}
paths=sorted(p for p in (DATA/'images').rglob('*') if p.suffix.lower() in ['.jpg','.jpeg','.png'])
with ThreadPoolExecutor(max_workers=4) as pool: records=list(pool.map(read_image,paths))
assert len(records)==1416
parent=list(range(len(records)))
def find(i):
    while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
    return i
def union(a,b): parent[find(a)]=find(b)
seen={}; buckets=defaultdict(list)
for i,r in enumerate(records):
    if r['sha256'] in seen: union(i,seen[r['sha256']])
    seen[r['sha256']]=i
    candidates=set()
    for band,(shift,bits) in enumerate([(0,13),(13,13),(26,13),(39,13),(52,12)]):
        key=(band,(r['dhash']>>shift)&((1<<bits)-1)); candidates.update(buckets[key]); buckets[key].append(i)
    for j in candidates:
        if (r['dhash']^records[j]['dhash']).bit_count()<=4: union(i,j)
groups=defaultdict(list)
for i in range(len(records)): groups[find(i)].append(i)
priority={'train':0,'val':1,'test':2}
for ids in groups.values():
    keep=max((records[i]['split'] for i in ids),key=priority.get)
    for i in ids: records[i]['group']=find(i); records[i]['included']=records[i]['split']==keep
CROP=ROOT/'crops'; CROP.mkdir(exist_ok=True)
rows=[]; rejected=Counter()
for r in records:
    if not r['included']: continue
    with Image.open(r['path']) as im:
        im=im.convert('RGB')
        for ob in r['objects']:
            if ob['class_id'] not in [0,7]: continue
            x1,y1,x2,y2=ob['bbox']; bw=x2-x1; bh=y2-y1
            if min(bw,bh)<4: rejected[r['split']]+=1; continue
            pad=.15*max(bw,bh)
            cropbox=[max(0,math.floor(x1-pad)),max(0,math.floor(y1-pad)),min(r['width'],math.ceil(x2+pad)),min(r['height'],math.ceil(y2+pad))]
            crop=ImageOps.pad(im.crop(cropbox),(128,128),method=Image.Resampling.BILINEAR,color=(114,114,114))
            dest=CROP/f"{r['split']}_{Path(r['image']).stem}_{ob['object_index']}.png"; crop.save(dest)
            rows.append({'image':r['image'],'source_path':r['path'],'split':r['split'],'group':r['group'],
                         'object_index':ob['object_index'],'bbox':ob['bbox'],'crop_bbox':cropbox,
                         'class_id':ob['class_id'],'label':int(ob['class_id']==0),'crop':str(dest)})
all_label_paths=list((DATA/'labels').rglob('*.txt'))
image_keys={(p.parent.name,p.stem) for p in paths}
orphans=[str(p.relative_to(DATA)) for p in all_label_paths if (p.parent.name,p.stem) not in image_keys]
SUMMARY={'zip_sha256':ZIP_SHA,'original_images':len(records),'groups':len(groups),
         'excluded_cross_split_images':[{'image':r['image'],'split':r['split'],'group':r['group']} for r in records if not r['included']],
         'orphan_labels':orphans,'rejected_small_boxes':dict(rejected),'splits':{}}
for s in ['train','val','test']:
    sr=[r for r in records if r['split']==s]; cr=[r for r in rows if r['split']==s]
    SUMMARY['splits'][s]={'original_images':len(sr),'included_images':sum(r['included'] for r in sr),
                         'no_helmet':sum(r['label']==0 for r in cr),'helmet':sum(r['label']==1 for r in cr),'crops':len(cr)}
for a,b in [('train','val'),('train','test'),('val','test')]:
    assert not ({r['group'] for r in rows if r['split']==a}&{r['group'] for r in rows if r['split']==b})
for split in ['train','val','test']:
    assert {r['label'] for r in rows if r['split']==split}=={0,1}, f'{split} 必須保留兩個類別'
assert not [r for r in records if not r['label_exists']], '有影像缺少對應標註，請檢查 ZIP'
save_json('data_summary.json',SUMMARY); save_json('manifest.json',rows); save_json('source_images.json',records)
print('Dataset audit:',json.dumps({
    'original_images':SUMMARY['original_images'],'groups':SUMMARY['groups'],
    'cross_split_images_excluded':len(SUMMARY['excluded_cross_split_images']),
    'orphan_labels':len(orphans),'rejected_small_boxes':dict(rejected),'splits':SUMMARY['splits']
},ensure_ascii=False,indent=2),flush=True)
print('PASS: source-image hash groups do not cross train/val/test')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,6,figsize=(10,4),layout='constrained')
for label in [0,1]:
    sample=[r for r in rows if r['split']=='train' and r['label']==label][:6]
    for ax,row in zip(axes[label],sample): ax.imshow(Image.open(row['crop'])); ax.axis('off'); ax.set_title('No helmet' if label==0 else 'Helmet')
fig.savefig(R/'training_samples.png',dpi=150); plt.show()


# %% [markdown]
# ## 3. CNN 基準與優化實驗（僅看訓練／驗證資料）
# 基準：手冊三層卷積 CNN，64×64，Adam、Dropout 0.5、30 epochs。
# 優化：ResNet18 CNN，ImageNet 預訓練特徵，128×128；先訓練新分類頭 3 epochs，再全網路微調 22 epochs。搭配水平翻轉、亮度／對比／飽和度增強、類別權重、AdamW 與 cosine 學習率。
# 兩者均只依驗證集選擇 checkpoint。最終以驗證 accuracy 為主、balanced accuracy 為次選擇模型；測試資料尚不推論。

# %%
class HeadDataset(Dataset):
    def __init__(self,split,transform): self.rows=[r for r in rows if r['split']==split]; self.transform=transform
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r['crop']) as im: x=self.transform(im.convert('RGB'))
        return x,r['label']
class ConstructionSafetyCNN(nn.Module):
    def __init__(self):
        super().__init__(); layers=[]
        for a,b in [(3,32),(32,64),(64,128)]:
            layers.extend([nn.Conv2d(a,b,3,1,1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)])
        self.features=nn.Sequential(*layers)
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(128*8*8,128),nn.ReLU(),nn.Dropout(.5),nn.Linear(128,2))
    def forward(self,x): return self.classifier(self.features(x))
def transforms_for(kind,train):
    if kind=='baseline':
        return transforms.Compose([transforms.Resize((64,64)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
    ops=[transforms.Resize((128,128))]
    if train: ops += [transforms.RandomHorizontalFlip(),transforms.ColorJitter(.2,.2,.15,.03),transforms.RandomAffine(8,translate=(.04,.04),scale=(.92,1.08))]
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
def make_loader(split,kind,train=False):
    ds=HeadDataset(split,transforms_for(kind,train))
    return DataLoader(ds,batch_size=64,shuffle=train,num_workers=2,pin_memory=True,
                      generator=torch.Generator().manual_seed(SEED),persistent_workers=False)
def epoch_pass(net,loader,loss_fn,optimizer=None):
    training=optimizer is not None; net.train(training); loss_sum=0.; count=0; cm=np.zeros((2,2),int); probs=[]; labels=[]
    # 分類頭預熱時，凍結骨幹的 BatchNorm 統計也保持不變。
    if training and hasattr(net,'fc') and not any(p.requires_grad for name,p in net.named_parameters() if not name.startswith('fc.')):
        net.eval(); net.fc.train()
    with torch.set_grad_enabled(training):
        for xx,yy in loader:
            xx=xx.to(device); yy=yy.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            logits=net(xx); loss=loss_fn(logits,yy)
            if training: loss.backward(); optimizer.step()
            pred=logits.argmax(1); true=yy.detach().cpu().numpy(); pp=pred.detach().cpu().numpy()
            np.add.at(cm,(true,pp),1); count+=len(yy); loss_sum+=loss.item()*len(yy)
            probs.extend(logits.softmax(1)[:,1].detach().cpu().tolist()); labels.extend(true.tolist())
    return {'loss':loss_sum/count,'accuracy':float(np.trace(cm)/count),
            'balanced_accuracy':float((cm.diagonal()/np.maximum(1,cm.sum(1))).mean()),'cm':cm.tolist(),'probs':probs,'labels':labels}
counts=np.bincount([r['label'] for r in rows if r['split']=='train'],minlength=2)
assert np.all(counts>0), '訓練集必須包含戴帽與未戴帽兩類'
weights=torch.tensor(counts.sum()/(2*counts),dtype=torch.float32,device=device)
experiments=[]; histories={}
def train_candidate(kind,net,epochs):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    net=net.to(device); trloader=make_loader('train',kind,True); valoader=make_loader('val',kind)
    loss_fn=nn.CrossEntropyLoss() if kind=='baseline' else nn.CrossEntropyLoss(weight=weights,label_smoothing=.02)
    if kind=='baseline': optimizer=torch.optim.Adam(net.parameters(),lr=.001)
    else:
        for p in net.parameters(): p.requires_grad=False
        for p in net.fc.parameters(): p.requires_grad=True
        optimizer=torch.optim.AdamW(net.fc.parameters(),lr=.001,weight_decay=.0001)
    history=[]; best=(-1.,-1.); start=time.time()
    for ep in range(1,epochs+1):
        if kind!='baseline' and ep==4:
            for p in net.parameters(): p.requires_grad=True
            optimizer=torch.optim.AdamW([{'params':[p for name,p in net.named_parameters() if not name.startswith('fc.')],'lr':.0001},
                                         {'params':net.fc.parameters(),'lr':.0005}],weight_decay=.0001)
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs-3,eta_min=.000005)
        t=time.time(); tr=epoch_pass(net,trloader,loss_fn,optimizer); va=epoch_pass(net,valoader,loss_fn)
        if kind!='baseline' and ep>=4: scheduler.step()
        row={'epoch':ep,'train_loss':tr['loss'],'train_accuracy':tr['accuracy'],'val_loss':va['loss'],
             'val_accuracy':va['accuracy'],'val_balanced_accuracy':va['balanced_accuracy'],'seconds':time.time()-t}
        history.append(row)
        score=(va['accuracy'],va['balanced_accuracy'])
        if score>best:
            best=score; best_epoch=ep
            torch.save({'state_dict':net.state_dict(),'kind':kind,'epoch':ep,'val_accuracy':va['accuracy'],
                        'val_balanced_accuracy':va['balanced_accuracy'],'classes':['no_helmet','helmet'],
                        'input_size':64 if kind=='baseline' else 128,'zip_sha256':ZIP_SHA},R/f'{kind}_best.pt')
        save_json(f'{kind}_history.json',history)
        print(f"{kind} epoch {ep:02d}/{epochs}: train={tr['accuracy']:.2%} val={va['accuracy']:.2%} balanced={va['balanced_accuracy']:.2%} ({time.time()-t:.1f}s)",flush=True)
    histories[kind]=history
    result={'kind':kind,'best_epoch':best_epoch,'val_accuracy':best[0],'val_balanced_accuracy':best[1],
            'seconds':time.time()-start,'epochs':epochs,'parameters':sum(p.numel() for p in net.parameters())}
    experiments.append(result); save_json('experiments.json',experiments)
    del net; torch.cuda.empty_cache()
    return result
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
baseline=train_candidate('baseline',ConstructionSafetyCNN(),30)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
optimized_net=models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
optimized_net.fc=nn.Sequential(nn.Dropout(.3),nn.Linear(optimized_net.fc.in_features,2))
optimized=train_candidate('resnet18',optimized_net,25)
del optimized_net
torch.cuda.empty_cache()
selected=max(experiments,key=lambda e:(e['val_accuracy'],e['val_balanced_accuracy']))
SELECTED_KIND=selected['kind']; save_json('model_selection.json',selected)
print('MODEL SELECTED USING VALIDATION ONLY:',json.dumps(selected),flush=True)


# %% [markdown]
# ## 4. 鎖定模型後的獨立測試（不以測試結果重新調整模型）

# %%
def load_net(kind):
    if kind=='baseline': net=ConstructionSafetyCNN()
    else:
        net=models.resnet18(weights=None); net.fc=nn.Sequential(nn.Dropout(.3),nn.Linear(net.fc.in_features,2))
    checkpoint=torch.load(R/f'{kind}_best.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(checkpoint['state_dict']); return net.to(device).eval()
net=load_net(SELECTED_KIND)
testloader=make_loader('test',SELECTED_KIND)
test=epoch_pass(net,testloader,nn.CrossEntropyLoss())
cm=np.array(test['cm']); n=int(cm.sum()); correct=int(np.trace(cm)); accuracy=correct/n
per_class={}
for k,name in enumerate(['no_helmet','helmet']):
    prec=float(cm[k,k]/max(1,cm[:,k].sum())); rec=float(cm[k,k]/max(1,cm[k,:].sum()))
    per_class[name]={'precision':prec,'recall':rec,'f1':2*prec*rec/max(1e-12,prec+rec),'support':int(cm[k,:].sum())}
METRICS={'accuracy':accuracy,'balanced_accuracy':test['balanced_accuracy'],'n_test':n,'n_correct':correct,
         'confusion_matrix':cm.tolist(),'per_class':per_class,'meets_90_percent':accuracy>=.9,
         'selected_kind':SELECTED_KIND,'selection':selected,'classification_threshold':.5,'test_evaluation_utc':datetime.now(timezone.utc).isoformat()}
save_json('metrics.json',METRICS)
predictions=[dict(r,true=int(y),prob_helmet=p,pred=int(p>=.5)) for r,y,p in zip(testloader.dataset.rows,test['labels'],test['probs'])]
save_json('test_predictions.json',predictions)
print(json.dumps(METRICS,ensure_ascii=False,indent=2),flush=True)
print(f"TEST RESULT: {correct}/{n} = {accuracy:.4%}; {'PASS >= 90%' if accuracy>=.9 else 'BELOW 90% TARGET'}",flush=True)
fig,axes=plt.subplots(1,2,figsize=(11,3.5),layout='constrained')
for kind,hist in histories.items():
    axes[0].plot([r['epoch'] for r in hist],[100*r['train_accuracy'] for r in hist],label=kind+' train',alpha=.55)
    axes[0].plot([r['epoch'] for r in hist],[100*r['val_accuracy'] for r in hist],label=kind+' validation')
    axes[1].plot([r['epoch'] for r in hist],[r['val_loss'] for r in hist],label=kind+' val loss')
axes[0].axhline(90,color='gray',ls='--'); axes[0].set(xlabel='Epoch',ylabel='Accuracy (%)',title='CNN training and validation')
axes[1].set(xlabel='Epoch',ylabel='Loss',title='Validation loss (different training objectives)')
for ax in axes: ax.legend(fontsize=7); ax.grid(alpha=.2)
fig.savefig(R/'learning_curves.png',dpi=180); plt.show()
fig,ax=plt.subplots(figsize=(5,4),layout='constrained'); ax.imshow(cm,cmap='Blues')
for i in range(2):
    for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=22,color='white' if cm[i,j]>cm.max()/2 else 'black')
ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['No helmet','Helmet'],yticklabels=['No helmet','Helmet'],xlabel='Predicted',ylabel='Ground truth',title=f'Construction-PPE test accuracy {accuracy:.2%}')
fig.savefig(R/'confusion_matrix.png',dpi=180); plt.show()


# %% [markdown]
# ## 5. 安全帽與電子圍籬警報
# 人員框使用同一影像的 Person 標註。頭部中心須位於人員框上方 60% 範圍，且至少 50% 頭部框被人員框涵蓋，再選擇最小的合適人員框。足部取人員框底邊中點，含圍籬邊界視為入侵。
# 警報 = 未戴帽 OR 入侵。為展示四種組合，從驗證集依檔名順序選取兩張分類正確且可配對人員框的照片；兩張照片各設定內／外圍籬。這是規則示範，不是入侵事件資料集準確率；選取不影響獨立測試成績。

# %%
def match_person(row):
    source=next(r for r in records if r['path']==row['source_path'])
    hx1,hy1,hx2,hy2=row['bbox']; cx=(hx1+hx2)/2; cy=(hy1+hy2)/2; area=(hx2-hx1)*(hy2-hy1)
    candidates=[]
    for obj in source['objects']:
        if obj['class_id']!=6: continue
        x1,y1,x2,y2=obj['bbox']
        overlap=max(0,min(x2,hx2)-max(x1,hx1))*max(0,min(y2,hy2)-max(y1,hy1))
        if x1<=cx<=x2 and y1<=cy<=y1+.6*(y2-y1) and overlap/max(1,area)>=.5:
            candidates.append(obj['bbox'])
    return min(candidates,key=lambda b:(b[2]-b[0])*(b[3]-b[1])) if candidates else None
def predict_crop(row):
    with Image.open(row['crop']) as im: xx=transforms_for(SELECTED_KIND,False)(im.convert('RGB')).unsqueeze(0).to(device)
    with torch.inference_mode(): p=float(net(xx).softmax(1)[0,1])
    return int(p>=.5),p
examples={}; fallback_examples={}
for row in sorted((r for r in rows if r['split']=='val'),key=lambda r:(r['image'],r['object_index'])):
    if row['label'] in examples: continue
    person=match_person(row)
    if person is None: continue
    source=next(r for r in records if r['path']==row['source_path'])
    footx=(person[0]+person[2])/2; footy=person[3]
    if not (5<footx<source['width']-5 and 10<footy<source['height']-3): continue
    label,p=predict_crop(row)
    candidate={'row':row,'person':person,'pred':label,'prob':p}
    fallback_examples.setdefault(row['label'],candidate)
    if label==row['label']: examples[label]=candidate
    if len(examples)==2: break
for target,candidate in fallback_examples.items(): examples.setdefault(target,candidate)
assert len(examples)==2, '驗證集未找到兩類可配對人員框的示範，請檢查標註'
def intrusion(person,poly):
    foot=((person[0]+person[2])/2.,float(person[3]))
    return bool(cv2.pointPolygonTest(np.asarray(poly,np.float32),foot,False)>=0),foot
def alarm_rule(label,inside): return bool(label==0 or inside)
checks=[]; fig,axes=plt.subplots(2,2,figsize=(11,10),layout='constrained')
for k,(label,inside) in enumerate([(1,False),(1,True),(0,False),(0,True)]):
    ex=examples[label]; row=ex['row']; person=ex['person']
    frame=np.array(Image.open(row['source_path']).convert('RGB')); h,w=frame.shape[:2]
    fx=(person[0]+person[2])/2; fy=person[3]
    if inside:
        dx=min(max(8,.12*w),fx-1,w-fx-1); up=min(max(8,.10*h),fy-1); down=min(max(2,.04*h),h-fy-1)
        poly=[[fx-dx,fy-up],[fx+dx,fy-up],[fx+dx,fy+down],[fx-dx,fy+down]]
    else:
        if fx>w/2: x1,x2=1,max(2,min(.30*w,fx-5))
        else: x1,x2=min(w-2,max(.70*w,fx+5)),w-1
        poly=[[x1,.68*h],[x2,.68*h],[x2,h-1],[x1,h-1]]
    actual,foot=intrusion(person,poly); pred,p=predict_crop(row); alarm=alarm_rule(pred,actual)
    expected_alarm=alarm_rule(label,inside)
    check={'case':'ABCD'[k],'image':row['image'],'split':'val','object_index':row['object_index'],
           'head_bbox':row['bbox'],'person_bbox':person,'person_bbox_source':'dataset Person annotation',
           'danger_polygon':poly,'foot_point':foot,'label':label,'pred_label':pred,'prob_helmet':p,
           'expected_inside':inside,'inside':actual,'alarm':alarm,'expected_alarm':expected_alarm,
           'passed':pred==label and actual==inside and alarm==expected_alarm}
    checks.append(check)
    drawpoly=np.round(poly).astype(np.int32); overlay=frame.copy(); cv2.fillPoly(overlay,[drawpoly],(255,170,20))
    frame=cv2.addWeighted(frame,.8,overlay,.2,0); cv2.polylines(frame,[drawpoly],True,(255,150,0),max(2,w//400))
    color=(230,35,40) if alarm else (15,180,60); thickness=max(2,w//350)
    x1,y1,x2,y2=person; cv2.rectangle(frame,(x1,y1),(x2,y2),color,thickness)
    hx1,hy1,hx2,hy2=row['bbox']; cv2.rectangle(frame,(hx1,hy1),(hx2,hy2),(20,160,245),thickness)
    cv2.circle(frame,(round(foot[0]),round(foot[1])),max(4,w//150),color,-1)
    text='DANGER ALARM!' if alarm else 'SAFE'
    cv2.putText(frame,text,(max(2,x1),max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,max(.5,w/1300),color,max(1,thickness))
    Image.fromarray(frame).save(R/f'alarm_{check["case"]}.png')
    ax=axes.flat[k]; ax.imshow(frame); ax.axis('off')
    ax.set_title(f"{check['case']}: {'HELMET' if label else 'NO HELMET'} / {'INSIDE' if inside else 'OUTSIDE'} / {'ALARM' if alarm else 'SAFE'}",fontsize=10,color='#c62828' if alarm else '#147a3e')
    ax.text(.01,-.025,f"{row['image']} | P(helmet)={p:.3f} | Person box: dataset annotation",transform=ax.transAxes,fontsize=8)
fig.savefig(R/'alarm_dashboard.png',dpi=170); plt.show()
poly=[[10,10],[30,10],[30,30],[10,30]]
assert intrusion([10,0,30,20],poly)[0] and intrusion([10,0,30,10],poly)[0]
assert not intrusion([10,0,30,9],poly)[0]
for label in [0,1]:
    for inside in [False,True]: assert alarm_rule(label,inside)==(label==0 or inside)
ALARMS={'cases':checks,'scenarios_passed':sum(c['passed'] for c in checks),'geometry_passed':3,'logic_passed':4}
save_json('alarm_checks.json',ALARMS)
print(f"Real-image scenarios {ALARMS['scenarios_passed']}/4; geometry 3/3; alarm logic 4/4",flush=True)
print(json.dumps(ALARMS,ensure_ascii=False,indent=2),flush=True)


# %% [markdown]
# ## 6. 整理並下載回傳資料
# 最後一格會下載 `Construction-PPE_Colab_執行結果.zip`。裡面包含指標、模型權重、訓練紀錄、逐筆測試預測、資料切分清單、混淆矩陣和警報畫面。
#
# **請另外保存筆記本**：「檔案 → 下載 → 下載 .ipynb」，不要清除輸出。將結果 ZIP 與含輸出的 .ipynb 一起回傳，之後依實際結果製作正式 PDF。
#
# 若前面中途報錯，也可以單獨執行這一格，下載已保存的紀錄；再把錯誤保留在 .ipynb 回傳。若結果 ZIP 沒有自動下載，可在左側「檔案」找到 `/content/Construction-PPE_Colab_執行結果.zip`，右鍵下載。

# %%
# 這一格可獨立執行，前面失敗時也能打包已保存的紀錄。
from pathlib import Path
import json, zipfile, shutil, hashlib
from datetime import datetime, timezone
from google.colab import files
base=Path('/content/construction_ppe_assignment')
runs=sorted(p for p in (base/'runs').glob('*') if p.is_dir())
assert runs, '尚無執行紀錄；請先完成第一格的環境設定與資料上傳'
result_dir=runs[-1]
def read_result(name):
    p=result_dir/name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
metrics=read_result('metrics.json'); alarms=read_result('alarm_checks.json'); environment=read_result('environment.json')
assets=result_dir/'demo_sources'; assets.mkdir(exist_ok=True)
if alarms:
    for case in alarms['cases']:
        source=base/'datasets'/environment['zip_sha256']
        source_records=read_result('source_images.json') or []
        matching=next((r for r in source_records if r['split']==case['split'] and r['image']==case['image']),None)
        source=Path(matching['path']) if matching else source/'images'/case['split']/case['image']
        if source.exists(): shutil.copy2(source,assets/f"{case['split']}_{case['image']}")
manifest=read_result('manifest.json') or []
test_assets=result_dir/'test_crops'; test_assets.mkdir(exist_ok=True)
for row in manifest:
    if row['split']=='test' and Path(row['crop']).exists():
        shutil.copy2(row['crop'],test_assets/Path(row['crop']).name)
checks={'colab_executed':bool(environment and environment.get('execution_platform')=='Google Colab'),
        'specified_zip_verified':bool(environment and environment.get('dataset_content_sha256')=='7be7945027f260fe347fcf2afa1062f61ed39dfdcb77aeb12697ce6324b04d37'),
        'training_completed':(result_dir/'experiments.json').exists() and len(read_result('experiments.json') or [])==2,
        'test_completed':metrics is not None,'test_accuracy_at_least_90':bool(metrics and metrics['accuracy']>=.9),
        'alarm_scenarios_passed':bool(alarms and alarms['scenarios_passed']==4),
        'geometry_and_logic_passed':bool(alarms and alarms['geometry_passed']==3 and alarms['logic_passed']==4),
        'formal_pdf_pending':True}
(result_dir/'requirements_check.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
status='TEST NOT COMPLETED' if not metrics else f"TEST ACCURACY: {metrics['accuracy']:.4%} ({metrics['n_correct']}/{metrics['n_test']})"
summary=['Construction-PPE / Google Colab',status,
         'ALARM SCENARIOS: '+(f"{alarms['scenarios_passed']}/4" if alarms else 'NOT COMPLETED'),
         '請將本 ZIP 與含執行輸出的 .ipynb 一起回傳，依實際結果完成正式 PDF。',
         '檔案含模型權重、訓練紀錄、資料摘要、逐筆預測、測試裁切與警報圖；未重複打包原始資料集。',
         '模型選擇只使用驗證集；準確率是已提供頭部框的二分類結果。']
(result_dir/'結果摘要.txt').write_text(chr(10).join(summary),encoding='utf-8')
# 每個檔案的內容雜湊可供回傳後核對完整性。
index=[]
for path in sorted(result_dir.rglob('*')):
    if path.is_file() and path.name!='bundle_manifest.json':
        with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        index.append({'path':str(path.relative_to(result_dir)),'bytes':path.stat().st_size,'sha256':digest})
(result_dir/'bundle_manifest.json').write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')
bundle=Path('/content/Construction-PPE_Colab_執行結果.zip')
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
    for path in sorted(result_dir.rglob('*')):
        if path.is_file(): z.write(path,'results/'+str(path.relative_to(result_dir)))
print(status,flush=True)
print(json.dumps(checks,ensure_ascii=False,indent=2),flush=True)
print(f'回傳結果包：{bundle} ({bundle.stat().st_size/1e6:.1f} MB)',flush=True)
files.download(str(bundle))
print('最後請再用「檔案 → 下載 → 下載 .ipynb」保存含輸出的筆記本。',flush=True)


# %% [markdown]
# ## 結論
# 圖表與數據均由實際執行產生，沒有預填測試準確率。若測試低於 90%，檢核檔會如實顯示未達標。
# 請以這份筆記本最後輸出的數值為準，不沿用其他資料集的 96.87%。正式 PDF 待回傳實際結果後完成。
