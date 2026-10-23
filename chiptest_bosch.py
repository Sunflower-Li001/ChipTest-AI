"""真实具名刻蚀过程与终测研究页面。"""
import json
import altair as alt
import pandas as pd
import streamlit as st
from chiptest_api_client import ApiError,get_json,request
from chiptest_ui import hero,section_heading,themed_chart

def main():
    hero('真实刻蚀工艺研究','由气体流量、压力、射频功率等过程轨迹，估计每片晶圆的终测刻蚀深度。','BOSCH / REAL PROCESS')
    try: info=get_json('/bosch/catalog')
    except ApiError:
        st.warning('刻蚀研究服务尚未就绪，请重新启动本地应用加载完整功能。')
        return
    for col,title,key in zip(st.columns(4),['真实过程晶圆','有九点终测的晶圆','真实过程通道','独立保留测试晶圆'],['process_wafers','paired_wafers','channels',None]):
        col.metric(title,info[key] if key else info['splits']['test'])
    st.info('这是独立的真实刻蚀研究任务；三工序闭环驾驶舱使用另行生成的同片模拟数据，两者不混充。')
    tabs=st.tabs(['深度预测','过程信号','数据与实验说明'])
    with tabs[0]:
        st.write('要回答的问题：这片晶圆加工完后，大约刻掉了多少微米的硅？')
        st.caption('输入是完整加工过程的44通道统计量；答案是该片9个测量点刻蚀深度的中位数。属于加工结束后的软测量，不是开工前预测。')
        names=[row['name'] for row in info['models']]
        model=st.selectbox('深度预测模型',names,index=names.index(info['default']),key='bosch_model')
        if st.button('运行真实刻蚀保留测试',key='bosch_detect',type='primary'):
            st.session_state['bosch_result']=request('POST','/bosch/test-detect',data={'model_name':model}).json()
        result=st.session_state.get('bosch_result')
        if result:
            st.metric('平均预测误差',f"{result['mae_um']:.3f} µm")
            st.caption('平均相差多少微米，越小越好；测试只有15片晶圆，不能据此声称跨工厂通用。当前显示模型：'+result['model'])
            frame=pd.DataFrame(result['records']).rename(columns={'experiment_key':'晶圆编号','date':'实验日期','lot':'批次','points':'测量点数','si_depth_um':'真实深度µm','prediction_um':'预测深度µm','error_um':'预测减真实µm'})
            st.dataframe(frame,hide_index=True,width='stretch')
            plotted=frame.melt(id_vars=['晶圆编号'],value_vars=['真实深度µm','预测深度µm'],var_name='类型',value_name='深度µm')
            chart=alt.Chart(plotted).mark_line(point=True).encode(x=alt.X('晶圆编号:N',sort=None),y=alt.Y('深度µm:Q',scale=alt.Scale(zero=False)),color='类型:N',tooltip=['晶圆编号','类型','深度µm'])
            st.altair_chart(themed_chart(chart.properties(height=270)),width='stretch',theme=None)
            st.download_button('导出深度预测结果',frame.to_csv(index=False).encode('utf-8-sig'),'bosch_predictions.csv','text/csv')
    with tabs[1]:
        # IDs are read from the current, hash-checked test result rather than user-built paths.
        test=get_json('/bosch/test-wafers')
        wafer=st.selectbox('真实测试晶圆',test,key='bosch_wafer')
        trace=get_json('/bosch/trace',params={'wafer':wafer})
        channel=st.selectbox('查看过程信号',['Pressure','Gas1Flow','SourceRFLoadPower','PlatenRFLoadPower','Heater1Temp'],format_func=lambda key:{'Pressure':'腔体压力 · Pressure','Gas1Flow':'气路1流量 · Gas1Flow','SourceRFLoadPower':'源射频负载功率','PlatenRFLoadPower':'台面射频负载功率','Heater1Temp':'加热器1温度'}[key],key='bosch_channel')
        data=pd.DataFrame(trace['records']); data=data[data.channel==channel]
        chart=alt.Chart(data).mark_line(color='#4ee1c4').encode(x=alt.X('elapsed_seconds:Q',title='本次轨迹经过时间（秒）'),y=alt.Y('value:Q',title='设备记录数值',scale=alt.Scale(zero=False)),tooltip=['elapsed_seconds','value'])
        st.altair_chart(themed_chart(chart.properties(height=300)),width='stretch',theme=None)
        st.caption(f"真实记录 {trace['raw_rows']} 个时间点，图中等间隔展示 {trace['shown_rows']} 点；训练使用全轨迹聚合。"+trace['units'])
        st.caption('Gas1Flow仅表示设备气路编号，资料没有公开气路编号与化学气体的对应关系，不猜测为某种气体。')
    with tabs[2]:
        section_heading('真实数据怎样使用','DATA PROVENANCE')
        st.markdown('[发布方原始数据与CC BY 4.0许可](https://zenodo.org/records/17122442)')
        st.write(info['target']); st.write(info['protocol']); st.write(info['source_audit']); st.write(info['units'])
        st.dataframe(pd.DataFrame([{'模型':row['name'],'验证平均误差µm':row['validation']['mae_um'],'测试平均误差µm':row['test']['mae_um'],'只猜训练平均值的测试误差µm':row['test']['train_mean_baseline_mae_um']} for row in info['models']]),hide_index=True,width='stretch')
        st.caption('默认模型只依据验证集平均误差选择；两份模型固定超参，无测试集调参。原始文件已核对发布方MD5，并记录SHA-256。')
        st.download_button('导出研究实验说明',json.dumps(info,ensure_ascii=False,indent=2).encode('utf-8'),'bosch_experiment.json','application/json')
