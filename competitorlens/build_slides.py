"""Create a seven-slide HTML presentation and a print backup from saved results."""
import html
import json
import re
import shutil
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

ROOT=Path(__file__).resolve().parents[1]
F=ROOT/'output/competitorlens/final'

def main():
    d=json.loads((F/'data.json').read_text());ev=json.loads((F/'evaluation.json').read_text())
    run=json.loads((ROOT/'output/competitorlens/cluster/run_summary.json').read_text())
    cost=json.loads((ROOT/'output/competitorlens/cloud/cost_summary.json').read_text())
    dest=F/'slides';dest.mkdir(exist_ok=True)
    shutil.copytree(F/'figures',dest/'figures',dirs_exist_ok=True)
    screenshot=F/'demo-screenshot.jpg'
    if not screenshot.exists():raise ValueError('Capture and inspect the actual demo before creating the presentation')
    shutil.copy2(screenshot,dest/'demo-screenshot.jpg')
    brands=d['brands'];op=d['opportunities']
    aspect=max(d['aspect_summary'],key=lambda x:x['negative_review_share'] if x['segment']=='Wireless in-ear' and x['sample_mentions']>=30 else -1)
    texts=[
      "Hello, I’m Jianan Huang. CompetitorLens is my Industry Track project. It helps a product manager compare headphone brands and inspect customer evidence before choosing a problem to investigate.",
      "An overall rating hides different experiences. A review can praise sound but complain about charging. My question is: which experiences deserve closer investigation, and what evidence supports that choice? The product workflow connects a brand comparison to original passages and a proposed validation task.",
      f"I started with about forty-four million Electronics reviews. A four-node EC2 Spark cluster produced about three million cleaned headphone reviews. The detailed brand study contains about three hundred fifty-three thousand reviews. A stratified sample of {d['meta']['model_reviews']:,} supports text analysis. Spark ran in about seven minutes, and the models use EC2 CPUs with no paid model API.",
      "Here I choose comparable products and brands, open an experience dimension, and inspect the original review evidence. I can also search for a specific problem and export a brief. The analysis is precomputed, so the demonstration does not require a running cloud cluster.",
      "The aspect matrix surfaces candidate patterns for source inspection. These experimental estimates need human verification. Product mix also matters: a popular item can dominate a brand’s overall rating. I show that sensitivity and let users inspect the evidence instead of collapsing everything into a single ranking.",
      f"In the assistant-reviewed pilot, E5 retrieval scored sixty-eight percent precision, versus forty percent for TF-IDF. Sentiment agreement was only fifty-eight percent, so automated brand scoring needs human verification. The interface exposes this limitation. These exploratory reference judgments still require independent human review.",
      "The result is a working research tool and evidence-linked product hypotheses. A product team can turn a recurring issue into a concrete usability or engineering test. The data are historical and observational, so the tool supports investigation rather than proving current product quality or defect rates. Thank you.",
    ]
    zh=[
      '开场说明：这是 Industry Track 的 AI 产品原型，用户是做竞品研究的产品经理。',
      '解释为什么平均星级不够：一条评论对不同体验方面可能态度不同。目标是帮助选择值得调查的问题。',
      '讲清三个规模：完整输入约 4,389 万、清洗耳机约 301 万、品牌范围约 35.3 万。模型只分析分层样本。四台 EC2 实际参与 Spark。',
      '演示约 40 秒：无线入耳式；选择 TOZO、Soundcore、Samsung；点击 Connection 或 Battery；查看原文；点一个预置检索；导出 brief。需要时使用截图备用。',
      '解释图表分母：提到该方面的抽样评论中，包含负面反馈的加权占比。不能说成故障率。产品构成敏感性说明品牌总分并不稳定。',
      '评估必须如实说明标签来自助手辅助审阅，不是假装人工标注。展示真实结果，即使语义检索没有在所有问题上更好。',
      '收尾强调可落地：让 PM 带着证据决定下一步验证任务。保留历史数据、抽样、模型误判和产品差异的局限。',
    ]
    wc=sum(len(re.findall(r"\b[\w’-]+\b",x)) for x in texts)
    if wc>410:raise ValueError(f'Presentation script too long: {wc}')
    counts=[('Electronics input',f"{d['meta']['source_reviews']/1e6:.1f}M"),('Cleaned headphones',f"{d['meta']['clean_headphone_reviews']/1e6:.2f}M"),('Brand study',f"{d['meta']['core_reviews']/1000:.1f}K"),('NLP sample',f"{d['meta']['model_reviews']:,}")]
    mix_candidates=[]
    for row in d['brand_summary']:
        if row['segment']!='Wireless in-ear':continue
        equal=next(x['product_equal_mean_rating'] for x in d['product_mix_sensitivity'] if x['brand']==row['brand'] and x['segment']==row['segment'])
        mix_candidates.append({'brand':row['brand'],'review':row['mean_rating'],'equal':equal})
    mix=max(mix_candidates,key=lambda x:abs(x['review']-x['equal']))
    slides=[
      {'title':'CompetitorLens','subtitle':'Comparing headphone brands with review evidence','html':'<p class="author">Jianan Huang</p><p class="track">Industry Track · DSAN 6000</p>','kind':'cover'},
      {'title':'Which experience deserves investigation?','subtitle':'A product manager needs comparable feedback and inspectable evidence','html':'<div class="workflow"><div><strong>Compare brands</strong><p>Use the same headphone type and experience dimensions.</p></div><div><strong>Inspect evidence</strong><p>Read the original passages behind each comparison.</p></div><div><strong>Define a test</strong><p>Turn a recurring issue into a validation task.</p></div></div><div class="quote">A review can praise the sound and criticize the battery.</div>'},
      {'title':'Distributed preparation, focused text analysis','subtitle':'The full input supports the data pipeline; the sample supports NLP','html':'<div class="dataflow">'+''.join(f'<div><strong>{v}</strong><span>{k}</span></div>' for k,v in counts)+'</div><div class="architecture"><div><h3>EC2 Spark cluster</h3><p>1 master + 3 workers</p><p>All three workers executed tasks.</p></div><div><h3>EC2 CPU models</h3><p>E5 retrieval + DeBERTa aspect sentiment</p><p>No paid model API calls</p></div></div><p class="callout">Spark pipeline: '+f'{run["elapsed_seconds"]/60:.2f} minutes'+'. Cloud startup and NLP measured separately.</p>'},
      {'title':'A comparison opens directly to evidence','subtitle':'Select a segment, compare brands, inspect a passage and export a brief','html':'<div class="demo-image"><img src="demo-screenshot.jpg" alt="Actual CompetitorLens research workbench"></div><a class="demo-link" href="../demo/index.html" target="_blank" rel="noopener">Open interactive demo</a>'},
      {'mix':mix,'title':'Treat model signals as hypotheses','subtitle':'Historical wireless in-ear cohort · experimental model output','html':f'<div class="exhibits"><figure><img src="figures/aspect_heatmap.png" alt="Weighted negative aspect feedback comparison"></figure><div class="mix-callout"><h3>Product mix changes the summary</h3><strong>{mix["review"]:.2f} → {mix["equal"]:.2f}</strong><p>{mix["brand"]} mean star rating</p><p>Review weighting → equal product-family weighting</p><small>Observed product mix is a sensitivity check.</small></div></div><p class="small-note">Aspect denominator: sampled reviews mentioning the aspect. Mixed feedback counts as containing negative feedback. These are not measured failure rates.</p>'},
      {'title':'Evaluate the models and expose their limits','subtitle':'Assistant-reviewed pilot · independent human validation remains necessary','html':f'<div class="evaluation"><div><h3>Retrieval Precision@5</h3><p><strong>{ev["retrieval"]["semantic_precision_at_5"]:.0%}</strong> E5</p><p><strong>{ev["retrieval"]["tfidf_precision_at_5"]:.0%}</strong> TF-IDF</p><span>{ev["retrieval"]["questions"]} research questions</span></div><div><h3>Aspect sentiment pilot</h3><p><strong>{ev["sentiment"]["accuracy"]:.0%}</strong> agreement</p><p>{ev["sentiment"]["n"]} real aspect passages</p><span>Assistant-authored references</span></div></div><p class="callout">Inspect errors, sample sizes and source passages before using a result.</p>'},
      {'title':'Use the evidence to plan the next experiment','subtitle':'Product opportunities are hypotheses to validate','html':'<div class="closing">'+''.join(f'<article><h3>{html.escape(o["title"])}</h3><p>{html.escape(o["validation"])}</p></article>' for o in op[:2])+'</div><p class="small-note">Historical data · self-selected reviewers · product-mix differences · model-derived labels</p><p class="closing-line">A working research tool, with evidence behind the next question.</p>'},
    ]
    pages=[]
    source='Source: Amazon Reviews 2023; saved CompetitorLens analyses, December 2026'
    times=[20,30,35,55,50,35,30]
    for i,s in enumerate(slides):
        pages.append(f'<section class="slide {s.get("kind","")}" id="slide-{i+1}" aria-label="Slide {i+1}"><h1>{html.escape(s["title"])}</h1><p class="subtitle">{html.escape(s["subtitle"])}</p><div class="content">{s["html"]}</div><footer><span>{source if i else "Jianan Huang · December 2026"}</span><span>{i+1} / 7</span></footer><aside class="notes"><strong>Speaker notes · {times[i]} seconds</strong><p>{html.escape(texts[i])}</p><p lang="zh">{zh[i]}</p></aside></section>')
    css='''*{box-sizing:border-box}html,body{margin:0;background:#e9edf1;color:#10182e;font-family:"Helvetica Neue",Helvetica,Arial,sans-serif}.slide{position:relative;display:none;width:1280px;height:720px;background:#fff;padding:48px 56px 46px;overflow:hidden;transform-origin:top left}.slide.active{display:block}h1{font-size:40px;line-height:1.15;letter-spacing:-1px;margin:0 0 10px;color:#125c57}p{margin:0 0 12px}h3{font-size:25px;line-height:1.25;margin:0 0 16px}.subtitle{font-size:22px;color:#536077;margin-bottom:27px}.content{height:500px;position:relative}footer{position:absolute;bottom:20px;left:56px;right:56px;display:flex;justify-content:space-between;font-size:12px;color:#647084}.cover{padding-top:150px}.cover h1{font-size:86px;letter-spacing:-4px}.cover .subtitle{font-size:32px;max-width:900px;line-height:1.35;margin-top:18px}.cover .content{height:auto}.author{font-size:24px;margin-top:48px}.track{font-size:21px;color:#007c73}.workflow{display:grid;grid-template-columns:repeat(3,1fr);gap:38px;margin-top:52px}.workflow>div{border-top:3px solid #19867b;padding-top:24px}.workflow strong{font-size:28px}.workflow p{font-size:22px;line-height:1.5;color:#475569;margin-top:16px}.quote{font-size:29px;margin-top:65px;border-left:4px solid #19867b;padding-left:24px;max-width:1000px}.dataflow{display:flex;justify-content:space-between;border-bottom:1px solid #d2d8df;padding:15px 0 28px}.dataflow strong{display:block;font-size:48px;color:#007c73;letter-spacing:-1px}.dataflow span{font-size:20px;color:#475569}.architecture{display:grid;grid-template-columns:1fr 1fr;gap:65px;margin-top:38px}.architecture p{font-size:23px;color:#475569}.callout{font-size:22px;margin-top:34px;padding-top:20px;border-top:1px solid #d2d8df}.demo-image{height:445px;display:flex;align-items:center;justify-content:center;overflow:hidden}.demo-image img{width:100%;height:100%;object-fit:contain;object-position:top}.demo-link{display:inline-block;position:absolute;right:0;bottom:0;padding:10px 17px;background:#007c73;color:#fff;text-decoration:none;font-size:20px;border-radius:4px}.mix-callout{padding-left:25px}.mix-callout strong{font-size:49px;color:#007c73;display:block;margin:20px 0}.mix-callout p{font-size:23px;color:#475569;line-height:1.45}.mix-callout small{font-size:17px;color:#647084}.exhibits{display:grid;grid-template-columns:1.4fr 1fr;gap:15px;align-items:center;height:395px}figure{margin:0}figure img{width:100%;display:block}.small-note{font-size:16px;color:#647084;line-height:1.5;margin-top:20px}.evaluation{display:grid;grid-template-columns:1fr 1fr;gap:70px;padding:35px 0}.evaluation strong{font-size:47px;color:#007c73;vertical-align:middle}.evaluation p{font-size:25px}.evaluation span{font-size:21px;color:#647084}.closing{margin-top:30px;display:grid;grid-template-columns:1fr 1fr;gap:50px}.closing article{border-top:3px solid #19867b;padding-top:25px}.closing p{font-size:22px;line-height:1.5;color:#475569}.closing-line{font-size:27px;color:#125c57;margin-top:45px}.notes{display:none}.toolbar{position:fixed;bottom:12px;left:50%;transform:translateX(-50%);display:flex;gap:8px;align-items:center;background:#10182ef2;color:#fff;padding:7px 12px;border-radius:6px;font-size:13px;z-index:10}.toolbar button,.toolbar a{font:inherit;color:white;border:1px solid #647084;background:transparent;border-radius:3px;padding:5px 10px;cursor:pointer;text-decoration:none}.toolbar span{min-width:55px;text-align:center}.show-notes .slide.active .notes{display:block;position:absolute;inset:150px 56px 65px;background:#fff;padding:25px;border:1px solid #d2d8df;overflow:auto;font-size:21px;line-height:1.6;z-index:5}.notes p{margin-top:18px}@media print{body{background:white}.slide{display:block!important;transform:none!important;break-after:page;page-break-after:always}.toolbar,.notes{display:none!important}@page{size:1280px 720px;margin:0}}'''
    js='''let i=Number(location.hash.slice(1)||1)-1;const ss=[...document.querySelectorAll('.slide')];function show(n){i=Math.max(0,Math.min(ss.length-1,n));ss.forEach((s,j)=>s.classList.toggle('active',j===i));document.getElementById('page').textContent=(i+1)+' / '+ss.length;history.replaceState(null,'','#'+(i+1));fit()}function fit(){const scale=Math.min(innerWidth/1280,(innerHeight-45)/720);ss.forEach(s=>{s.style.transform='scale('+scale+')';s.style.marginLeft=Math.max(0,(innerWidth-1280*scale)/2)+'px'})}document.getElementById('prev').onclick=()=>show(i-1);document.getElementById('next').onclick=()=>show(i+1);document.getElementById('notes').onclick=()=>document.body.classList.toggle('show-notes');addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();show(i+1)}if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();show(i-1)}if(e.key==='Home')show(0);if(e.key==='End')show(6);if(e.key.toLowerCase()==='n')document.body.classList.toggle('show-notes')});addEventListener('resize',fit);show(i);'''
    document='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CompetitorLens · DSAN 6000 presentation</title><style>'+css+'</style>'+''.join(pages)+'<div class="toolbar"><button id="prev">Previous</button><span id="page"></span><button id="next">Next</button><button id="notes">Notes</button><a href="speaker_notes.html" target="_blank">Script</a></div><script>'+js+'</script></html>'
    (dest/'index.html').write_text(document)
    notes='<!doctype html><html lang="en"><meta charset="utf-8"><title>CompetitorLens speaker notes</title><style>body{max-width:900px;margin:40px auto;padding:20px;font:18px/1.7 Arial,sans-serif;color:#162238}h1,h2{color:#125c57}.zh{background:#f4f7f7;padding:14px}small{color:#647084}section{margin:35px 0}</style><h1>CompetitorLens speaker notes</h1><p>Target: 4 minutes 15 seconds, including the demonstration. '+str(wc)+' English words. Allow about 35–45 seconds for interaction.</p>'+''.join(f'<section><h2>{i+1}. {html.escape(s["title"])}</h2><small>Time budget: {times[i]} seconds</small><p>{html.escape(texts[i])}</p><p class="zh" lang="zh">{zh[i]}</p></section>' for i,s in enumerate(slides))+'</html>'
    notes=notes.replace('</html>', '<hr><section lang="zh"><h2>答辩准备（不计入演讲稿）</h2><p><strong>项目目标是什么？</strong> 帮助产品经理从耳机竞品评论里找到值得继续调查的体验问题，并保留支持下一步实验的原文证据。当前输出是研究原型和验证假设。</p><p><strong>用了什么 AI？</strong> E5 把问题和评论转成向量，做语义检索；DeBERTa 判断指定体验方面的情感。方面候选由显式规则选出。使用了预训练模型推理，没有训练一个大模型，也没有调用付费模型 API。</p><p><strong>为什么有三个数据规模？</strong> 约 4,389 万条是完整 Electronics 输入；约 301 万条是清洗后的耳机评论；35.3 万条是指定品牌、产品类型和年份范围。4,760 条是其中用于模型推理的分层样本，不能把样本量写成全量 NLP。</p><p><strong>为什么需要 Spark？</strong> 完整解压输入约 21.06 GiB，大于单台机器实测 7.6 GiB RAM。四台 EC2 实际执行分布式扫描、join、去重和汇总。文本模型分析和本地界面使用紧凑结果，以控制费用。</p><p><strong>图里的百分比是什么意思？</strong> 在提到某个方面的抽样评论中，包含负面反馈的加权比例。分层权重恢复符合英文启发式筛选的人群构成。混合情感计入包含负面反馈，不能解释成硬件故障率。</p><p><strong>项目的局限是什么？</strong> 数据到 2023 年，评论者自选择；品牌产品构成不同，型号和版本可能混合；规则会误匹配，模型会误判；评估标签来自助手审阅，需要独立人工验证。下一步要用访谈、可用性任务或工程复现验证假设。</p></section></html>')
    (dest/'speaker_notes.html').write_text(notes)
    (dest/'timing.json').write_text(json.dumps({'slides':7,'target_seconds':sum(times),'english_script_words':wc,'estimated_100_wpm_with_45s_demo_seconds':wc/100*60+45,'slide_time_budgets':times},indent=2))
    (dest/'speaker_script.txt').write_text('\n\n'.join(f'{i+1}. {s["title"]}\n{texts[i]}\n\n中文提示：{zh[i]}' for i,s in enumerate(slides)))
    backup_pdf(dest,slides,counts,ev,run,op)
    print(json.dumps({'slides':7,'script_words':wc,'target_seconds':sum(times)}))

def backup_pdf(dest,slides,counts,ev,run,op):
    c=canvas.Canvas(str(dest/'CompetitorLens_Slides.pdf'),pagesize=(1280,720))
    c.setTitle('CompetitorLens - Presentation backup');c.setAuthor('Jianan Huang')
    from reportlab.platypus import Paragraph
    from reportlab.lib.styles import ParagraphStyle
    def para(text,x,y,width=520,size=23,color='#475569'):
        p=Paragraph(html.escape(text),ParagraphStyle('body',fontName='Helvetica',fontSize=size,leading=size*1.4,textColor=color))
        _,h=p.wrap(width,500);p.drawOn(c,x,y-h);return h
    def label(text,x,y,size=26):
        c.setFillColorRGB(.07,.36,.34);c.setFont('Helvetica-Bold',size);c.drawString(x,y,text)
    for i,s in enumerate(slides):
        if i!=0:
            c.setFillColorRGB(.07,.36,.34);c.setFont('Helvetica-Bold',38);c.drawString(55,655,s['title'])
            c.setFillColorRGB(.32,.38,.47);c.setFont('Helvetica',21);c.drawString(55,615,s['subtitle'])
        if i==0:
            label('CompetitorLens',55,500,76)
            para(s['subtitle'],55,450,1100,size=29)
            para('Jianan Huang',55,320,size=28);para('Industry Track · DSAN 6000',55,270,size=24)
        elif i==1:
            for x,title,text in [(55,'Compare brands','Use the same headphone type and experience dimensions.'),(455,'Inspect evidence','Read the original passages behind each comparison.'),(855,'Define a test','Turn a recurring issue into a validation task.')]:
                c.setStrokeColorRGB(.1,.52,.48);c.line(x,530,x+340,530);label(title,x,485,27);para(text,x,450,340)
            para('A review can praise the sound and criticize the battery.',55,230,1100,size=28,color='#125c57')
        elif i==2:
            for k,(name,value) in enumerate(counts):
                x=55+k*295;label(value,x,505,47);para(name,x,475,260,size=20)
            label('EC2 Spark cluster',55,350);para('1 master + 3 workers. All three workers executed tasks.',55,310)
            label('EC2 CPU models',680,350);para('E5 retrieval + DeBERTa aspect sentiment. No paid model API calls.',680,310)
            para(f'Spark pipeline: {run["elapsed_seconds"]/60:.2f} minutes. Startup and NLP measured separately.',55,170,1120,size=22)
        elif i==3:c.drawImage(str(dest/'demo-screenshot.jpg'),55,100,1170,465,preserveAspectRatio=True,anchor='c')
        elif i==4:
            c.drawImage(str(dest/'figures/aspect_heatmap.png'),40,180,690,390,preserveAspectRatio=True,anchor='c')
            mix=s['mix'];para('Product mix changes the summary',780,515,430,size=27,color='#125c57')
            label(f'{mix["review"]:.2f} → {mix["equal"]:.2f}',780,390,47)
            para(mix['brand']+' mean star rating',780,350,430,size=24)
            para('Review weighting to equal product-family weighting',780,290,430,size=23)
            para('Experimental aspect outputs; verify source passages. Mixed feedback counts as containing negative feedback. These are not measured failure rates.',55,135,1160,size=17)
        elif i==5:
            label('Retrieval Precision@5',55,515);label('Aspect sentiment pilot',680,515)
            label(f'{ev["retrieval"]["semantic_precision_at_5"]:.0%}',55,425,56);para('E5',240,460,200,size=25)
            label(f'{ev["retrieval"]["tfidf_precision_at_5"]:.0%}',55,335,56);para('TF-IDF',240,370,200,size=25)
            para('10 research questions',55,280,size=22)
            label(f'{ev["sentiment"]["accuracy"]:.0%}',680,425,56);para('agreement',865,460,300,size=25)
            para('60 real aspect passages. Assistant-authored references; independent human validation pending.',680,355,510,size=22)
            para('Inspect errors, sample sizes and source passages before using a result.',55,170,1120,size=24,color='#125c57')
        elif i==6:
            for x,o in zip([55,680],op[:2]):
                c.setStrokeColorRGB(.1,.52,.48);c.line(x,540,x+530,540)
                h=para(o['title'],x,510,520,size=28,color='#125c57');para(o['validation'],x,475-h,520,size=23)
            para('Historical data · self-selected reviewers · product-mix differences · model-derived labels',55,210,1160,size=18)
            para('A working research tool, with evidence behind the next question.',55,140,1160,size=27,color='#125c57')
        else:
            raw=re.sub('<[^>]+>',' ',s['html']);raw=html.unescape(re.sub(r'\s+',' ',raw)).strip()
            p=Paragraph(html.escape(raw),ParagraphStyle('body',fontName='Helvetica',fontSize=26,leading=42,textColor='#26364d'))
            _,h=p.wrap(1120,430);p.drawOn(c,55,565-h)
        c.setFillColorRGB(.4,.44,.5);c.setFont('Helvetica',12);c.drawString(55,25,'Amazon Reviews 2023; CompetitorLens saved analyses');c.drawRightString(1225,25,f'{i+1} / 7');c.showPage()
    c.save()

if __name__=='__main__':main()
