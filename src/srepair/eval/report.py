"""Render a self-contained Chinese development report from frozen eval records."""
from __future__ import annotations
import argparse
import base64
import html
import json
import os
from pathlib import Path

import numpy as np


LABELS = {"raw": "原始选区", "smooth16": "邻域平滑", "pointsam_mask": "Point-SAM 掩码输入",
          "pointsam_topk": "Point-SAM 前4点输入", "repair_small": "训练的小网络",
          "repair_pointnet2": "训练的 PointNet++"}
PROTOCOLS = {"text": "文本：同名部件集合", "click": "点击：单个部件实例"}


def method_label(method, protocol):
    if protocol == "click" and method.startswith("pointsam_"):
        return "Point-SAM 同一点击"
    return LABELS.get(method, method)


def load(path):
    return json.loads(Path(path).read_text())


def render(run, mesh_preview=None):
    run = Path(run)
    config = load(run / "config.json")
    if config["test_semantic_evaluation"] or config["split"] != "val":
        raise ValueError("This report template is for seen-val development only")
    os.environ.setdefault("MPLCONFIGDIR", str(run / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial Unicode MS", "axes.unicode_minus": False,
                         "font.size": 10, "savefig.dpi": 160})
    protocols = config["protocols"]
    methods = list(load(run / protocols[0] / "summary.json"))
    fig, axes = plt.subplots(1, len(protocols), figsize=(12, 4.2), squeeze=False)
    sections = []
    for i, protocol in enumerate(protocols):
        summary = load(run / protocol / "summary.json")
        shown = [m for m in methods if not (protocol == "click" and m == "pointsam_topk")]
        values = [100 * summary[m]["mean"]["iou"] for m in shown]
        err = np.array([[values[j] - 100 * summary[m]["ci"]["iou"][0],
                         100 * summary[m]["ci"]["iou"][1] - values[j]] for j, m in enumerate(shown)]).T
        ax = axes[0, i]
        colors = ["#889aa7", "#317d98", "#ba763e", "#79834e"][:len(shown)]
        ax.bar(range(len(shown)), values, yerr=err, capsize=4, color=colors)
        ax.set_xticks(range(len(shown)), [method_label(m, protocol).replace("Point-SAM ", "Point-SAM\n") for m in shown])
        ax.set_ylim(0, 100); ax.set_ylabel("类别平均 IoU（%）")
        ax.set_title(PROTOCOLS[protocol]); ax.grid(axis="y", alpha=.18); ax.set_axisbelow(True)
        for j, value in enumerate(values): ax.text(j, value + err[1, j] + 2, f"{value:.2f}", ha="center")
        rows = []
        for m in shown:
            v = summary[m]["mean"]; ci = summary[m]["ci"]["iou"]
            threshold = config.get('method_thresholds',{}).get(m,config['threshold'])
            rows.append(f"<tr><td>{html.escape(method_label(m,protocol))}（阈值 {threshold:g}）</td><td>{v['iou']*100:.2f}%</td>"
                        f"<td>[{ci[0]*100:.2f}, {ci[1]*100:.2f}]</td><td>{v['precision']*100:.2f}%</td>"
                        f"<td>{v['recall']*100:.2f}%</td><td>{v['background_fpr']*100:.2f}%</td></tr>")
        sections.append(f"<h2>{PROTOCOLS[protocol]}</h2><p>{summary['raw']['n_objects']} 个物体，"
                        f"{summary['raw']['n_targets']} 个目标。各方法使用表内记录的概率阈值，判定规则为 ≥。</p>"
                        "<table><tr><th>方法</th><th>IoU ↑</th><th>95% 物体区间</th><th>精确率 ↑</th><th>召回率 ↑</th><th>背景误选率 ↓</th></tr>"
                        + "".join(rows) + "</table>")
    fig.suptitle("v2 真实提示：55 个已见类别开发物体", fontsize=15)
    fig.tight_layout(); fig.savefig(run / "metrics.png", bbox_inches="tight"); plt.close(fig)

    # Fixed illustrative case: first Chair object in sorted ID order, target 0.
    fig, axes = plt.subplots(len(protocols), len(methods)+1, figsize=(3*(len(methods)+1), 3.6*len(protocols)),
                             subplot_kw={"projection": "3d"}, squeeze=False)
    cases = []
    for ri, protocol in enumerate(protocols):
        summary = load(run / protocol / "summary.json")
        oid = next(o for o in sorted(summary['raw']['objects']) if summary['raw']['objects'][o]['category'] == 'Chair')
        folder = Path(config['objects_root']) / oid
        meta = load(folder / 'meta.json')
        points = np.load(folder / 'points.npy', allow_pickle=False)
        gt = np.load(folder / ('gt_mask_set.npy' if protocol == 'text' else 'gt_mask_instance.npy'), allow_pickle=False)[0]
        shown = [m for m in methods if not (protocol == "click" and m == "pointsam_topk")]
        masks = [gt.astype(bool)] + [np.load(run / 'predictions' / m / protocol / (oid+'.npy'), allow_pickle=False)[0] >= config.get('method_thresholds',{}).get(m,config['threshold']) for m in shown]
        titles = ['正确选区'] + [method_label(m, protocol) for m in shown]
        center = (points.max(0)+points.min(0))/2; half = np.ptp(points, axis=0).max()/2
        for ci, (ax, mask, title) in enumerate(zip(axes[ri], masks, titles)):
            ax.scatter(points[~mask,0],points[~mask,2],points[~mask,1],s=2,c='#ced4da',alpha=.35)
            ax.scatter(points[mask,0],points[mask,2],points[mask,1],s=4,c='#16858b',alpha=.9)
            ax.set_xlim(center[0]-half,center[0]+half);ax.set_ylim(center[2]-half,center[2]+half);ax.set_zlim(center[1]-half,center[1]+half)
            ax.view_init(20,35);ax.set_box_aspect((1,1,1));ax.set_axis_off();ax.set_title(title,fontsize=10)
        for ax in axes[ri, len(titles):]: ax.set_visible(False)
        target = meta['set_targets' if protocol=='text' else 'instance_targets'][0]
        cases.append({'protocol':protocol,'object_id':oid,'target_id':0,'target':target,
                      'selection_rule':'first Chair object by sorted ID; target row 0; not selected by performance'})
    fig.tight_layout();fig.savefig(run/'fixed_cases.png',bbox_inches='tight');plt.close(fig)
    (run/'visualization_cases.json').write_text(json.dumps(cases,indent=2))

    edit_sections=[]; controls_total=0;controls_passed=0; observed_success=[]
    for protocol in protocols:
        if not (run/protocol/'edit_summary.json').exists():continue
        edits=load(run/protocol/'edit_summary.json');rows=[]
        observed_success.extend(v['summary']['mean']['success'] for v in edits.values() if v['summary'])
        for key,item in edits.items():
            method,operator,mode=key.split('/')
            if mode!='soft' or (protocol == 'click' and method == 'pointsam_topk'):continue
            v=item['summary']['mean']
            rows.append(f"<tr><td>{html.escape(method_label(method,protocol))}</td><td>{'伸缩' if operator=='stretch' else '弯曲'}</td>"
                        f"<td>{100*v['success']:.2f}%</td><td>{v['target_nrmse']:.3f}</td><td>{100*v['non_target_rms_over_height']:.3f}%</td></tr>")
        controls=load(run/protocol/'gt_edit_controls.json');controls_total+=len(controls)
        controls_passed+=sum(bool(x['evaluation']['success']) for x in controls)
        edit_sections.append(f"<h3>{PROTOCOLS[protocol]} · 软权重</h3><table><tr><th>方法</th><th>操作</th><th>成功率 ↑</th><th>目标位移 NRMSE ↓</th><th>非目标 RMS / 高度 ↓</th></tr>"+''.join(rows)+"</table>")
    def embedded_image(path):
        path = Path(path)
        return f"<img alt='{html.escape(path.name)}' src='data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}'>"
    def image(name):return embedded_image(run/name)
    decision_html = ""
    if (run/'pointsam_adapter_selection.json').exists():
        decision = load(run/'pointsam_adapter_selection.json')
        decision_html = f"<p>文本适配按事先记录的开发集平均 IoU 规则选择 <strong>{html.escape(decision['selected_text_adapter'])}</strong>，已记录至 decisions.md。这个选择不代表它显著优于另一种适配，也不代表最终测试成绩。点击协议仍使用相同原始点击，与这次文本适配选择无关。</p>"
    mesh_html = ""
    if mesh_preview is not None:
        preview = Path(mesh_preview)
        manifest = load(preview/'preview_manifest.json')
        mesh_html = ("<h2>固定网格示例：点击后弯曲</h2><p>与点云示例相同的首个开发集椅子、第一个目标。所有方法共享原始网格、变形参数及三近邻权重插值；原始网格哈希已与数据来源核验。</p>"
                     + embedded_image(preview/'click_bend.png') +
                     "<p>GT 列也是把稀疏点标签插值到网格顶点的参考，并非完整顶点真值；边界锯齿和误传播仍可能出现。这里仅展示编辑后果，不能证明网格连通性或结构自然。其余三幅图、源网格哈希和参数见 mesh_preview 的预览清单。</p>")
    edit_warning = (f"<p><strong>实际选区方法的编辑成功率仍低：本次所有协议／方法／软硬设置中，类别平均成功率最高仅 {100*max(observed_success):.2f}%。</strong>GT 对照通过只验证算子与指标；不能据此称实际编辑可靠。</p>" if observed_success else "")
    content=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Yunxiang · 开发集评测交付</title>
<style>body{{font:16px/1.8 system-ui,'PingFang SC',sans-serif;background:#f3f5f6;color:#1d2e3a;margin:0}}main{{max-width:1100px;margin:32px auto;padding:40px;background:white}}h1{{font-size:29px}}h2{{font-size:22px;margin-top:32px}}h3{{font-size:18px}}table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:10px;border-bottom:1px solid #dce2e7;text-align:left}}th{{background:#edf3f7}}img{{max-width:100%;height:auto}}.note{{background:#edf5fa;border-left:4px solid #247493;padding:15px}}code{{font-size:13px;overflow-wrap:anywhere}}@media(max-width:650px){{main{{margin:0;padding:20px}}table{{font-size:12px}}td,th{{padding:6px}}}}</style><main>
<p>2026 年 11 月 25 日 · C / Yunxiang · 开发结果</p><h1>评估、基线与受控编辑：实际运行交付</h1>
<div class="note">本页只使用 seen-val 开发物体；没有运行封存 test。当前配置的开发比较不代表最终最佳配置或测试成绩。文本与点击是两个独立任务。</div>
{image('metrics.png')}{''.join(sections)}
{decision_html}
<p>统计先平均物体内目标，再在类别内平均物体，最后等权平均六类。区间按类别分层重采样物体，共 {config['bootstrap_resamples']} 次。确定性基线没有训练种子差异；这些区间不包含模型和适配方案选择的不确定性。</p>
<h2>固定示例</h2><p>每个协议均展示按 ID 排序的第一把椅子、其第一个目标，未按结果挑选。完整 ID 和目标记录见 visualization_cases.json。</p>{image('fixed_cases.png')}
<h2>一次受控编辑的后果</h2><p>GT 选区正确性对照：{controls_passed}/{controls_total} 通过。所有方法共享原点云、轴、支点和变形参数；伸缩系数 1.2，弯曲 20°。硬选区的完整结果另存 edit_summary.json。</p>
{edit_warning}
{''.join(edit_sections)}
<p>成功必须同时满足：完成度 0.8–1.2，目标位移 NRMSE ≤0.5，非目标 RMS 位移 ≤物体高度的 0.002 倍。没有根据当前成绩放宽条件。成功率低时，应检查失败原因及连续误差，不应只提高阈值制造成功。</p>
<p>这个实验衡量选区错误造成的点位移，不能证明网格连通性、拓扑或形变自然。软权重只是算法输出的使用方式，不将其解释为校准过的概率。</p>
{mesh_html}
<h2>Point-SAM 适配边界</h2><p>使用官方公开权重；点 RGB 从已有可见渲染视角投影取色，再按官方训练／评测约定映射到 [-1,1]，未见点灰色映射为 0。归一化中心与尺度只来自点云。CPU 路径以 PyTorch 实现采样和 gather，并保留普通 LayerNorm，未验证与官方 CUDA 路径逐位一致；使用 512 组、每组 64 点。点击使用原始 xyz，位置和数量不变；文本掩码／前四点两种适配在开发集比较。多个候选掩码只按模型预测质量选择，未用 GT 选最佳掩码。</p>
<p>这里的 Point-SAM 没有在本项目数据上微调；因其预训练包含多个三维数据源、完整训练对象名单未公开，不能据此宣称测试对象对预训练模型也严格未见。</p>
<h2>复现与待交接</h2><p>config.json 记录数据路径、代码哈希、阈值和样本名单；input_hashes.json 绑定输入；逐目标 records.json、逐物体统计、配对区间和预测概率均保留。预测侧车文件检查点顺序、目标顺序、原始提示和可见性，防止版本混用。</p>
<p>B 负责模型与统一训练入口，C 负责使用该入口训练 E6 的 PointNet++ 对照，并汇总 E4/E5。当前开发训练不能替代团队在 E1–E3 后选定的关键配置与多种子最终实验；接口测试不等于 E1–E7 已完成。</p>
</main></html>"""
    (run/'report.html').write_text(content)
    print(run/'report.html')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--mesh-preview',type=Path)
    args=p.parse_args()
    render(args.run,args.mesh_preview)
