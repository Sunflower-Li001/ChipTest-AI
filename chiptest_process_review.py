"""工艺图像复核的展示层；尺寸来自既有图像测量，不重新加工或改变实验状态。"""
import base64
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from chiptest_api_client import get_json
from chiptest_ui import themed_chart


def measured(event, branch):
    return float(event[branch]['vision']['measured_nm'])


def reduction(event, profile):
    target = profile['target']
    return abs(measured(event, 'control') - target) - abs(measured(event, 'closed') - target)


def preferred_event(state, profiles):
    verified = {row['details'].get('sequence') for row in state['audit'] if row['action'] == 'feedback_verified'}
    return next((event['sequence'] for event in reversed(state['events'])
                 if event['sequence'] in verified and reduction(event, profiles[event['stage']]) > 0),
                state['events'][-1]['sequence'])


def geometry_svg(stage, value, target, tolerance, maximum, zoom_span, color):
    """Both branches share maximum and zoom_span. Depth increases downward."""
    defs = '''<defs><linearGradient id="silicon" x2="0" y2="1"><stop stop-color="#78868b"/><stop offset="1" stop-color="#293d45"/></linearGradient>
      <pattern id="hatch" width="9" height="9" patternUnits="userSpaceOnUse"><path d="M0 9L9 0" stroke="#b4c4c8" opacity=".12"/></pattern>
      <marker id="arrow" markerWidth="7" markerHeight="7" refX="3.5" refY="3.5" orient="auto-start-reverse"><path d="M0 0L7 3.5L0 7" fill="#d6e7ea"/></marker></defs>'''
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 370" role="img"><title>{escape(stage)} · 图像测量 {value:g} nm · 两组同尺度</title>', defs]
    text = lambda x,y,s,fill='#a7bdc4',size=12: f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-family="sans-serif">{escape(str(s))}</text>'
    if stage == 'lithography':
        scale = 400 / maximum
        origin, top, floor = 70, 72, 225
        end = origin + value * scale
        band = origin + (target-tolerance)*scale
        parts += [f'<rect x="40" y="225" width="485" height="45" fill="url(#silicon)"/>',
                  f'<rect x="{origin}" y="{top}" width="{value*scale}" height="153" rx="3" fill="url(#silicon)" stroke="#a5b6bb"/>',
                  f'<rect x="{band}" y="45" width="{2*tolerance*scale}" height="240" fill="#4eddb5" opacity=".13"/>',
                  f'<path d="M{origin+target*scale} 42V285" stroke="#a4d6ca" stroke-dasharray="5 4"/>',
                  f'<path d="M{origin} 35H{end}" stroke="#d6e7ea" marker-start="url(#arrow)" marker-end="url(#arrow)"/>',
                  text(origin,26,f'关键线宽 {value:g} nm','#e4efef',14), text(40,295,'基底 / 光刻结构'), text(330,295,'虚线：目标边界')]
        center = origin + target*scale
        parts.append(f'<rect x="{center-12}" y="190" width="24" height="42" fill="none" stroke="#b9cdd0" stroke-dasharray="4 3"/>')
    else:
        scale = 215 / maximum
        origin = 43
        bottom, target_y = origin + value*scale, origin+target*scale
        lo, hi = origin+(target-tolerance)*scale, origin+(target+tolerance)*scale
        if stage == 'etching':
            parts += [f'<path d="M70 43H205V{bottom-7}Q205 {bottom} 212 {bottom}H318Q325 {bottom} 325 {bottom-7}V43H465V275H70Z" fill="url(#silicon)" stroke="#a6b4b9" stroke-width="2"/>',
                      '<path d="M70 50H200M330 50H465M70 58H200M330 58H465" stroke="#d4dfe1" opacity=".6"/>']
        else:
            parts += [f'<rect x="85" y="{origin}" width="355" height="{value*scale}" fill="url(#silicon)" stroke="#afbec0"/>',
                      f'<rect x="85" y="{bottom}" width="355" height="{275-bottom}" fill="#283e47"/>',
                      f'<rect x="85" y="{origin}" width="355" height="{value*scale}" fill="url(#hatch)"/>']
        parts += [f'<rect x="65" y="{lo}" width="410" height="{hi-lo}" fill="#46d9b0" opacity=".15"/>',
                  f'<path d="M65 {target_y}H475" stroke="#b7dfd3" stroke-dasharray="5 4"/>',
                  f'<path d="M500 {origin}V{bottom}" stroke="#dfebed" marker-start="url(#arrow)" marker-end="url(#arrow)"/>',
                  text(509,(origin+bottom)/2,f'{value:g} nm','#e6efef',14),
                  f'<path d="M50 {origin}V275" stroke="#75949f"/>',
                  f'<path d="M42 {origin}H56M42 {lo}H56M42 {target_y}H56M42 {hi}H56" stroke="#93b4bc"/>',
                  text(13,origin+4,'0'), text(5,lo-5,f'{target-tolerance:g}',size=10),
                  text(5,hi+12,f'{target+tolerance:g}',size=10), text(70,295,'基底 / 工艺截面'),
                  text(330,295,'深度向下 / nm' if stage=='etching' else '厚度向下 / nm'),
                  f'<rect x="205" y="{bottom-11}" width="120" height="22" fill="none" stroke="#afc5cc" stroke-dasharray="4 3"/>']
    # A small shared-scale local measurement detail, not an independently stretched image.
    start = target-zoom_span
    detail = lambda v: 80 + (v-start)/(2*zoom_span)*460
    parts += [text(70,320,'目标附近局部放大 · 两侧同倍率',size=11),
              '<path d="M70 344H550" stroke="#3e5c65"/>',
              f'<rect x="{detail(target-tolerance)}" y="332" width="{detail(target+tolerance)-detail(target-tolerance)}" height="24" fill="#45c8a7" opacity=".18"/>',
              f'<path d="M{detail(target)} 328V360" stroke="#b9d5d1" stroke-dasharray="3 3"/>',
              f'<circle cx="{detail(value)}" cy="344" r="5" fill="{color}"/>',
              text(70,368,f'{start:g}'), text(detail(target)-12,368,f'{target:g}'), text(515,368,f'{target+zoom_span:g} nm'), '</svg>']
    return ''.join(parts)


def comparison_card(event, branch, profile, maximum, zoom_span):
    data = event[branch]
    value, target = measured(event, branch), profile['target']
    dimensional_pass = abs(value-target) <= profile['tolerance']
    good = dimensional_pass and data['trusted'] and not data['vision']['extra_objects']
    color = '#50d4b0' if good else '#e4b25d'
    label = '闭环调整' if branch == 'closed' else '不调整对照'
    status = '进入目标范围' if good else '测量待复核' if not data['trusted'] else '存在额外目标' if data['vision']['extra_objects'] else '偏离目标范围'
    svg = geometry_svg(event['stage'],value,target,profile['tolerance'],maximum,zoom_span,color)
    image = base64.b64encode(svg.encode('utf-8')).decode('ascii')
    return f'''<section class="ct-process-card" style="--process-accent:{color}">
      <header><h3>{label}</h3><span>{status}</span></header>
      <img src="data:image/svg+xml;base64,{image}" alt="{escape(label)} · {escape(profile['output'])} {value:g} nm · 两侧同一尺度"/>
      <div class="ct-process-values"><div><small>{escape(profile['output'])}</small><strong>{value:g}<em> nm</em></strong></div>
      <div><small>目标偏差</small><strong>{value-target:+g}<em> nm</em></strong></div></div>
      <footer>图像标定 {data['vision']['pixel_size_nm']:g} nm/px · 额外目标 {data['vision']['extra_objects']} 个 · {'测量一致' if data['trusted'] else '测量不一致'}</footer></section>'''


def review(state, profiles):
    events = state['events']
    if not events:
        st.info('推进实验后可查看工艺尺寸复核。')
        return
    st.html('<style>'+(Path(__file__).parent/'assets/process_review.css').read_text(encoding='utf-8')+'</style>')
    by_sequence = {event['sequence']:event for event in events}
    options = list(by_sequence)
    default = preferred_event(state, profiles)
    sequence = st.selectbox('查看已产生的工序测量', options, index=options.index(default),
        format_func=lambda value:f"{by_sequence[value]['wafer_id']} · {profiles[by_sequence[value]['stage']]['name']} · 事件 {value}", key='loop_geometry_event_'+state['id'])
    event = by_sequence[sequence]
    profile = profiles[event['stage']]
    values = [measured(event,branch) for branch in ('closed','control')]
    maximum = max(*values,profile['target']+profile['tolerance']*3)*1.12
    span = max(profile['tolerance']*3, *(abs(v-profile['target'])*1.2 for v in values))
    with st.container(key='ct_process_review'):
        st.html(f'<div class="ct-process-heading"><h2>工艺尺寸复核</h2><span>仿真几何示意</span><small>同片晶圆 · 同一工序 · 同一测量尺度</small><b>目标 {profile["target"]:g} ± {profile["tolerance"]:g} nm</b></div>')
        for column,branch in zip(st.columns(2,gap='small'),('closed','control')):
            with column:
                st.html(comparison_card(event,branch,profile,maximum,span))
        diff = reduction(event,profile)
        before, after = (abs(v-profile['target']) for v in (values[1],values[0]))
        title = '两组图像测量一致' if values[0] == values[1] else '两组绝对偏差相同' if diff == 0 else f'绝对偏差{"减少" if diff>0 else "增加"} {abs(diff):g} nm'
        st.html(f'<div class="ct-process-change {"worse" if diff<0 else ""}"><strong>{title}</strong><span>不调整 {before:g} nm → 闭环调整 {after:g} nm</span></div>')
        st.caption('按既有几何图像测量值绘制；这是工程示意，不是真实 SEM。两组共享标尺和放大倍率，模拟结果不代表真实产线效果。')
        st.markdown('#### 后续测量是否稳定')
        records = [{'晶圆序号':item['wafer_index']+1,'方案':label,'图像测量nm':measured(item,branch),'事件':item['sequence']}
                   for item in events if item['stage']==event['stage'] for branch,label in [('closed','闭环调整'),('control','不调整对照')]]
        chart = alt.Chart(pd.DataFrame(records)).mark_line(point=True).encode(
            x=alt.X('晶圆序号:Q',axis=alt.Axis(tickMinStep=1),title='虚拟晶圆序号'),
            y=alt.Y('图像测量nm:Q',title=profile['output']+' / nm',scale=alt.Scale(zero=False)),
            color=alt.Color('方案:N',scale=alt.Scale(domain=['闭环调整','不调整对照'],range=['#50d4b0','#e4b25d'])),
            tooltip=['晶圆序号','方案','图像测量nm','事件'])
        band = alt.Chart(pd.DataFrame({'下界':[profile['target']-profile['tolerance']],'上界':[profile['target']+profile['tolerance']]})).mark_rect(color='#50d4b0',opacity=.10).encode(y='下界:Q',y2='上界:Q')
        target = alt.Chart(pd.DataFrame({'目标':[profile['target']]})).mark_rule(color='#bdcfc9',strokeDash=[5,4]).encode(y='目标:Q')
        marker = alt.Chart(pd.DataFrame({'晶圆序号':[event['wafer_index']+1]})).mark_rule(color='#8aabb5',strokeDash=[3,4]).encode(x='晶圆序号:Q')
        st.altair_chart(themed_chart((band+chart+target+marker).properties(height=235)),width='stretch',theme=None)
        st.caption('曲线覆盖本次实验已产生的全部同工序测量；竖线标出当前所选晶圆。图像测量有像素量化，不等同于连续传感器值。')
    with st.expander('原始几何测量图与复核依据'):
        for col,branch,label in zip(st.columns(2),('closed','control'),('闭环调整','不调整对照')):
            image = get_json(f"/loop/runs/{state['id']}/image/{sequence}",params={'branch':branch})
            col.image(base64.b64decode(image['png']),caption=label+' · 原始阈值测量图',width='stretch')
            col.caption(f"图像测量 {image['measurement']['measured_nm']:g} nm · 额外目标 {image['measurement']['extra_objects']} 个")

