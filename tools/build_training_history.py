"""Read historical runs and publish evidence-bound training charts; no model execution."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'Pipeline/docs/training_history'
OUT.mkdir(parents=True,exist_ok=True)
NAMES = ['shot_v4_cached512_20260928_r2','shot_v4_multidomain_ft_20261010']
RUNS = [ROOT/'output'/n for n in NAMES]
evidence = {}


def read(path):
    evidence[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def logs(path):
    evidence[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert [r['step'] for r in rows] == list(range(1,len(rows)+1))
    return rows


def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=150,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)


def smooth(values,n=50):
    sums=np.cumsum(np.r_[0.,values]);k=np.arange(len(values));starts=np.maximum(0,k+1-n)
    return (sums[k+1]-sums[starts])/(k+1-starts)


def curve(ax,rows,key,label,scale=1):
    x=np.array([r['step'] for r in rows]);y=np.array([r[key]*scale for r in rows])
    ax.plot(x,y,color='#5685a8',alpha=.14,lw=.45)
    ax.plot(x,smooth(y),color='#165e91',lw=1.3,label='Trailing 50-step mean')
    for e in sorted({r['epoch'] for r in rows})[1:]:
        start=next(r['step'] for r in rows if r['epoch']==e)
        ax.axvline(start,color='gray',alpha=.15,lw=.5)
    ax.set(title=label,xlabel='Optimizer step');ax.grid(alpha=.18)


def main():
    a,b=RUNS
    scratch,ft=logs(a/'train_clips.jsonl'),logs(b/'steps.jsonl')
    split=read(a/'split.json');manifest=read(b/'manifest.json')
    cfg=[read(a/'config.json'),read(b/'finetune_config.json')]
    provenance=read(b/'provenance.json')
    budget=10**(-38/10)
    weights=dict(mse=.03,low=.15,flat=.03,flow=.10,screen=.002,gain=.02)
    formula_errors=[]
    epoch_tables=[]
    for name,rows in zip(('scratch','finetune'),(scratch,ft)):
        for r in rows:
            r['quality_penalty']=r['quality_scale']*sum(weights[k]*r[k] for k in weights)/budget
        error=max(abs(r['loss']-r['bce']-r['quality_penalty']) for r in rows)
        formula_errors.append(error)
        assert error<1e-5, (name,error)
        keys=['step','epoch','loss','bce','quality_penalty','bit_acc','psnr','grad_norm','quality_scale','step_seconds','quant_changed']+list(weights)
        keys += [k for k in ('peak_cuda_allocated_gib','peak_cuda_reserved_gib') if k in rows[0]]
        with (OUT/(name+'_steps.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
        epochs=[]
        for e in sorted({r['epoch'] for r in rows}):
            selected=[r for r in rows if r['epoch']==e]
            epochs.append(dict(epoch=e,steps=len(selected),**{k:float(np.mean([r[k] for r in selected])) for k in keys if k not in ('step','epoch')}))
        epoch_tables.append(epochs)
        with (OUT/(name+'_epochs.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,list(epochs[0]));w.writeheader();w.writerows(epochs)
        fig,axes=plt.subplots(3,3,figsize=(14,10))
        for ax,(key,label,scale) in zip(axes.flat,[('loss','Total loss',1),('bce','BCE (512 coded bits)',1),('quality_penalty','Weighted quality penalty',1),('bit_acc','Training coded-bit accuracy (%)',100),('psnr','Training pre-encode PSNR (dB)',1),('grad_norm','Gradient norm before clipping',1),('quality_scale','Quality curriculum weight',1),('quant_changed','Changed quantized RGB values (%)',100),('step_seconds','Step time (seconds)',1)]):
            curve(ax,rows,key,label,scale)
        axes[0,0].legend(fontsize=8)
        fig.suptitle(f'{name}: raw observations + trailing mean; epochs separated by vertical lines',fontsize=13)
        save(fig,name+'_training')
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for ax,k in zip(axes.flat,weights):
        for rows,label in ((scratch,'scratch'),(ft,'finetune')):
            means=epoch_tables[0 if label=='scratch' else 1]
            ax.plot([r['epoch'] for r in means],[r[k] for r in means],'-o',ms=3,label=label)
        ax.set(title=k+' (raw epoch mean)',xlabel='Epoch within each separate run',yscale='log');ax.grid(alpha=.2)
    axes[0,0].legend();save(fig,'quality_loss_components')
    sv=[(int(p.stem.split('_')[-1]),read(p)) for p in sorted(a.glob('val_epoch_*.json'))]
    fv=[(0,read(b/'baseline_validation.json'))]+[(int(p.stem.split('_')[-1]),read(p)) for p in sorted(b.glob('validation_epoch_*.json')) if '.partial.' not in p.name]
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    for attack in ('quant','codec','half','half_codec'):
        axes[0].plot([e for e,r in sv],[100*r['metrics']['val_'+attack+'_bit_acc'] for e,r in sv],'-o',ms=3,label=attack)
        axes[1].plot([e for e,r in fv],[100*r['summary']['all'][attack]['payload_bit_accuracy'] for e,r in fv],'-o',ms=4,label=attack)
    axes[0].set(title='Scratch validation: 512 coded-bit accuracy',xlabel='Epoch (only observed validation epochs)',ylabel='Accuracy (%)')
    axes[1].set(title='Fine-tune validation: secret payload accuracy',xlabel='Fine-tune epoch (0 = pre-fine-tune baseline)',ylabel='Accuracy (%)')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8);ax.set_ylim(45,101)
    save(fig,'validation_recovery')
    qkeys=['psnr','flow_rms_8bit','screen_rms_8bit','gain_rms_8bit','flow_coverage','boundary_rms_8bit','within_rms_8bit']
    validation=[]
    for name,series in [('scratch',sv),('finetune',fv)]:
        for epoch,report in series:
            qs=[r.get('quality',r) for r in report['records']]
            passed=sum(q['psnr']>=35 and q['flow_rms_8bit']<=1 and q['screen_rms_8bit']<=1.5 and q['flow_coverage']>=.2 for q in qs)
            validation.append(dict(run=name,epoch=epoch,records=len(qs),quality_pass_fraction=passed/len(qs),**{k:float(np.mean([q[k] for q in qs])) for k in qkeys}))
    with (OUT/'validation_quality.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(validation[0]));w.writeheader();w.writerows(validation)
    fig,axes=plt.subplots(2,4,figsize=(16,7))
    for ax,k in zip(axes.flat,qkeys+['quality_pass_fraction']):
        for name in ('scratch','finetune'):
            if name == 'finetune' and k == 'within_rms_8bit':
                ax.text(.03,.06,'Fine-tune: N/A (chunk=1)',transform=ax.transAxes,fontsize=8)
                continue
            rows=[r for r in validation if r['run']==name]
            ax.plot([r['epoch'] for r in rows],[r[k] for r in rows],'-o',ms=3,label=name)
        ax.set(title=k,xlabel='Epoch within each separate run');ax.grid(alpha=.2)
        if k in ('psnr','flow_rms_8bit','screen_rms_8bit','flow_coverage'):
            ax.axhline(dict(psnr=35,flow_rms_8bit=1,screen_rms_8bit=1.5,flow_coverage=.2)[k],color='red',ls='--',alpha=.6)
    axes[0,0].legend(fontsize=8);save(fig,'validation_quality')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    curve(axes[0],ft,'peak_cuda_allocated_gib','Fine-tune peak CUDA allocated (GiB)')
    curve(axes[1],ft,'peak_cuda_reserved_gib','Fine-tune peak CUDA reserved (GiB)')
    save(fig,'finetune_memory')
    data=[]
    for domain in manifest['config']['datasets']:
        for splitname in ('train','test'):
            vs=[v for v in manifest['videos'] if v['dataset']==domain and v['split']==splitname]
            data.append(dict(domain=domain,split=splitname,videos=len(vs),eligible=sum(bool(v['segments']) for v in vs),segments=sum(len(v['segments']) for v in vs),frames=sum(s['frames'] for v in vs for s in v['segments'])))
    train_frames=sum(r['segment']['frames'] for r in ft)
    unique_frames=sum(r['frames'] for r in data if r['split']=='train')
    assert len(scratch)==8000 and len(ft)==2637 and train_frames==3*unique_frames
    summary=dict(scratch_split={k:len(v) for k,v in split.items()},scratch_unique_sequences=len({r['video'] for r in scratch}),scratch_unique_train_frames=sum(next(r['frames'] for r in scratch if r['video']==v) for v in {r['video'] for r in scratch}),scratch_frame_exposures=sum(r['frames'] for r in scratch),finetune_data=data,finetune_frame_exposures=train_frames,formula_max_abs_error=dict(zip(('scratch','finetune'),formula_errors)),epochs=dict(zip(('scratch','finetune'),epoch_tables)),validation_quality=validation)
    (OUT/'statistics.json').write_text(json.dumps(summary,indent=2))
    snapshot=b/'source_snapshot/train_shots_v4.py'
    evidence[str(snapshot.relative_to(ROOT))]=hashlib.sha256(snapshot.read_bytes()).hexdigest()
    (OUT/'sources.sha256.json').write_text(json.dumps(evidence,indent=2))
    table='| Domain | Split | Videos | Eligible | Segments | Eligible frames |\n|---|---|---:|---:|---:|---:|\n'
    for r in data:table+='| '+' | '.join(str(r[k]) for k in ('domain','split','videos','eligible','segments','frames'))+' |\n'
    text=f'''# 模型训练数据、损失函数与历史曲线

来源：`{NAMES[0]}` 与 `{NAMES[1]}`。仅解析原始记录，不重新训练；源文件SHA256见sources.sha256.json，逐步、逐轮和验证数据CSV均与图同目录。

## 数据规模

- 从零训练：REDS图像序列，train=200、val=40、test=30；实际8000条训练记录均为100帧，200个不同训练序列即20000个源帧，40轮累计800000帧次。训练每步随机512编码比特，随机按24或30fps使用同一序列；帧次不能当成独立数据量。
- 微调：四域train清单770视频，757个可嵌入，879段、{unique_frames}个合格源帧/轮，3轮2637步、{train_frames}帧次。13个无合格片段的训练视频保留在清单中，没有静默删除。
- 微调test：99视频，98个可嵌入、123段。逐轮验证取各域test按路径排序前ceil(10%)视频，共10视频12段；它是最终test子集，不能当作独立的验证/最终test集合。
- 微调从旧版本epoch35权重开始，不是从epoch40或质量合格的epoch15开始。旧训练40轮lr=1e-4；微调3轮lr=1e-5、新AdamW优化器。两阶段不拼接成连续43轮曲线。

{table}

## 损失函数

令残差r=水印帧−原帧，b=10^(-38/10)。

```text
L = BCEWithLogits(logits, 512随机目标比特) + lambda * Q
Q = (0.03*MSE + 0.15*LOW + 0.03*FLAT
     + 0.10*FLOW + 0.002*SCREEN + 0.02*GAIN) / b
```

| 项 | 计算含义 |
|---|---|
| BCE | 对扰动后片段提取的512 logits进行二元交叉熵；不是303秘密载荷BCE |
| MSE | RGB残差均方 |
| LOW | 残差按8、16、32尺度平均池化后的均方，再取尺度平均，抑制大范围亮度偏移 |
| FLAT | 残差平方除以由原图局部纹理决定的权重，平坦区惩罚更强 |
| FLOW | 光流对齐相邻残差后的可靠区域加权均方差 |
| SCREEN | 相邻帧残差在固定屏幕坐标的均方差 |
| GAIN | 相邻帧残差RMS幅度变化的均方 |

三项时间损失乘(fps/30)^2。lambda从零训练记录中取0、0.25、0.5、0.75、1；微调固定1，攻击阶段固定3。量化使用STE；阶段2起75%概率选择1/0.75/0.5缩放，阶段3还选择H264 CRF18/23/28并以STE反传。梯度范数记录为裁剪前数值，裁剪上限5。没有GAN、LPIPS或额外的元数据/UUID损失；文件层不由神经网络训练。

微调源码快照直接提供上述公式。旧run目录未包含同等源码快照，旧公式由现存实现与8000条日志逐条数值重建交叉核验，最大误差{formula_errors[0]:.3g}；微调最大误差{formula_errors[1]:.3g}。这验证已记录的组合权重，不宣称复原了全部历史源码。

## 曲线解读与口径

训练图浅线为所有原始step，深线为向后50步均值，不下采样、不删除异常点；竖线为epoch边界。质量分量为各epoch原始均值。验证仅画实际存在的报告：从零训练{len(sv)}个验证点，微调为基线和3轮验证。连接线只帮助阅读，不代表缺失epoch有测量。

训练bit_acc与早期val_*_bit_acc是512编码比特准确率；微调验证是303秘密载荷位准确率（已知发送端窗口，RS失败使用raw payload，不因CRC失败归零），两者分面展示，不相减作改善结论。质量图的pass_fraction仅统计PSNR≥35、flow≤1、screen≤1.5、coverage≥0.2同时通过的记录比例，均值过线不等于所有样本通过，也不等同旧版本包括恢复门槛的eligible字段。

旧验证40序列各评估24/30fps，80条记录；微调验证12片段。验证PSNR是编码前模型输出的质量，与README落盘对比视频PSNR不同。微调内存图为PyTorch峰值allocated/reserved，不是整机统一内存占用；旧日志没有对应内存字段，不补造。微调chunk=1没有chunk内相邻帧对，历史within_rms_8bit=0是空集合的返回值；图中标为N/A而非零闪烁。boundary/within按计算chunk划分，不是镜头边界，两次chunk=4与1的该项不能直接比较。数据集与攻击课程改变会影响loss，两个run的loss不能直接作为统一排名。

'''
    figures=[('scratch_training','从零训练：优化与训练指标'),('finetune_training','微调：优化与训练指标'),('quality_loss_components','六项质量损失分量'),('validation_recovery','验证恢复指标：分开标明编码比特/秘密载荷'),('validation_quality','验证空间及时序质量'),('finetune_memory','微调峰值CUDA内存')]
    for name,title in figures:text+=f'## {title}\n\n![{title}]({name}.png)\n\n[SVG]({name}.svg)\n\n'
    (OUT/'REPORT.md').write_text(text,encoding='utf-8')
    print(json.dumps(dict(scratch_steps=len(scratch),finetune_steps=len(ft),finetune_unique_frames=unique_frames,finetune_frame_exposures=train_frames,formula_errors=formula_errors,figures=len(figures)),indent=2))


if __name__=='__main__':main()
