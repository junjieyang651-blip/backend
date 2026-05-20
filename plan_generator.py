# -*- coding: utf-8 -*-
"""
plan_generator.py - 智能方案生成核心逻辑

根据灾害类型、规模、位置及道路信息，调用 DeepSeek AI 生成公路应急处置方案；
若 AI 调用失败则降级到规则匹配的模板方案。
"""

from typing import Dict, List, Any
from openai import OpenAI
import json

# ============================================================
# DeepSeek API 配置
# ============================================================
DEEPSEEK_API_KEY = "sk-ca9a57c04d424c6990eda7aa342409c3"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

SYSTEM_PROMPT = """你是一位资深的公路应急抢险专家，熟悉《公路灾害预警与应急抢通技术规程》等国标规范。
请根据灾害信息生成详细的应急抢险方案，要求：
1. 人员配置要具体到工种和人数
2. 装备清单要具体到型号和数量
3. 工序步骤要详细，包含时间节点
4. 安全注意事项要具体
5. 返回格式为JSON，包含以下字段：
{
  "plan_name": "方案名称",
  "personnel": [{"role": "工种", "count": 数量, "responsibility": "职责"}],
  "equipment": [{"name": "装备名称", "model": "型号", "count": 数量, "purpose": "用途"}],
  "procedures": [{"step": 步骤号, "name": "步骤名", "duration": "时间", "detail": "详细内容", "personnel": "负责人员"}],
  "estimated_time": "总预计时间",
  "safety_notes": ["注意事项1", "注意事项2"],
  "emergency_contacts": "应急联络要求"
}
只返回JSON，不要其他文字。"""


# ============================================================
# 规则库：人员编组模板
# ============================================================
PERSONNEL_RULES = {
    "landslide": {
        "small": [
            {"role": "指挥员", "count": 1, "responsibility": "统筹指挥现场作业，协调各方资源"},
            {"role": "挖掘机操作手", "count": 2, "responsibility": "操作挖掘机清理滑坡土方及危石"},
            {"role": "装载机操作手", "count": 1, "responsibility": "操作装载机转运渣土及散落物"},
            {"role": "安全员", "count": 1, "responsibility": "监测边坡稳定性，预警二次滑坡风险"},
            {"role": "交通疏导员", "count": 2, "responsibility": "设置警示标识，引导车辆分流绕行"},
        ],
        "medium": [
            {"role": "指挥员", "count": 1, "responsibility": "统筹指挥现场作业，协调各方资源"},
            {"role": "挖掘机操作手", "count": 3, "responsibility": "操作挖掘机清理滑坡土方及危石"},
            {"role": "装载机操作手", "count": 2, "responsibility": "操作装载机转运渣土及散落物"},
            {"role": "安全员", "count": 2, "responsibility": "监测边坡稳定性，预警二次滑坡风险"},
            {"role": "交通疏导员", "count": 3, "responsibility": "设置警示标识，引导车辆分流绕行"},
        ],
        "large": [
            {"role": "指挥员", "count": 2, "responsibility": "统筹指挥现场作业，分区域协调资源"},
            {"role": "挖掘机操作手", "count": 4, "responsibility": "操作挖掘机清理大规模滑坡土方及危石"},
            {"role": "装载机操作手", "count": 3, "responsibility": "操作装载机转运渣土及散落物"},
            {"role": "安全员", "count": 3, "responsibility": "监测边坡稳定性，预警二次滑坡风险，巡查作业面安全"},
            {"role": "交通疏导员", "count": 4, "responsibility": "设置警示标识，引导车辆分流绕行，维护远端分流点秩序"},
        ],
    },
    "flood": {
        "small": [
            {"role": "指挥员", "count": 1, "responsibility": "统筹指挥排水作业，协调电力及交通部门"},
            {"role": "泵车操作手", "count": 1, "responsibility": "操作移动泵车进行积水抽排"},
            {"role": "电工", "count": 1, "responsibility": "保障抽排供电安全，排查电气隐患"},
            {"role": "安全员", "count": 1, "responsibility": "监测水位变化，预警触电及溺水风险"},
        ],
        "medium": [
            {"role": "指挥员", "count": 1, "responsibility": "统筹指挥排水作业，协调电力及交通部门"},
            {"role": "泵车操作手", "count": 2, "responsibility": "操作移动泵车进行积水抽排"},
            {"role": "电工", "count": 2, "responsibility": "保障抽排供电安全，排查电气隐患，敷设临时电缆"},
            {"role": "安全员", "count": 2, "responsibility": "监测水位变化，预警触电及溺水风险"},
        ],
        "large": [
            {"role": "指挥员", "count": 2, "responsibility": "统筹指挥大规模排水作业，协调多部门联动作业"},
            {"role": "泵车操作手", "count": 3, "responsibility": "操作移动泵车进行积水抽排"},
            {"role": "电工", "count": 3, "responsibility": "保障抽排供电安全，排查电气隐患，敷设临时电缆"},
            {"role": "安全员", "count": 3, "responsibility": "监测水位变化，预警触电及溺水风险，巡查漫水区域"},
            {"role": "交通疏导员", "count": 2, "responsibility": "设置警示标识，引导车辆分流绕行，封锁涉水路段"},
        ],
    },
    "subsidence": {
        "small": [
            {"role": "指挥员", "count": 1, "responsibility": "统筹指挥注浆修复作业，协调检测与施工单位"},
            {"role": "注浆工", "count": 2, "responsibility": "操作注浆机进行地下空洞填充"},
            {"role": "测量员", "count": 1, "responsibility": "精确测量塌陷范围及深度，监测沉降变化"},
            {"role": "安全员", "count": 1, "responsibility": "监测塌陷区周边稳定性，预警二次塌陷风险"},
        ],
        "medium": [
            {"role": "指挥员", "count": 1, "responsibility": "统筹指挥注浆修复作业，协调检测与施工单位"},
            {"role": "注浆工", "count": 3, "responsibility": "操作注浆机进行地下空洞填充"},
            {"role": "测量员", "count": 1, "responsibility": "精确测量塌陷范围及深度，监测沉降变化"},
            {"role": "安全员", "count": 2, "responsibility": "监测塌陷区周边稳定性，预警二次塌陷风险"},
            {"role": "交通疏导员", "count": 2, "responsibility": "设置警示标识，引导车辆分流绕行"},
        ],
        "large": [
            {"role": "指挥员", "count": 2, "responsibility": "统筹指挥大规模注浆修复作业，分区域协调检测与施工资源"},
            {"role": "注浆工", "count": 5, "responsibility": "操作注浆机进行地下空洞填充"},
            {"role": "测量员", "count": 2, "responsibility": "精确测量塌陷范围及深度，监测沉降变化，实时报告高程数据"},
            {"role": "安全员", "count": 3, "responsibility": "监测塌陷区周边稳定性，预警二次塌陷风险，巡查作业面安全"},
            {"role": "交通疏导员", "count": 3, "responsibility": "设置警示标识，引导车辆分流绕行，维护远端分流点秩序"},
            {"role": "道路施工员", "count": 4, "responsibility": "进行路面铣刨、铺设及压实作业"},
        ],
    },
}

# ============================================================
# 规则库：装备清单模板
# ============================================================
EQUIPMENT_RULES = {
    "landslide": {
        "small": [
            {"name": "液压挖掘机", "model": "PC200", "count": 1, "purpose": "清理滑坡土方及危石"},
            {"name": "轮式装载机", "model": "ZL30", "count": 1, "purpose": "转运渣土及散落物"},
            {"name": "自卸运输车", "model": "东风天龙", "count": 3, "purpose": "外运滑坡弃方"},
            {"name": "液压破碎锤", "model": "HB20G", "count": 1, "purpose": "破碎大块危岩"},
            {"name": "警示标志牌", "model": "国标反光", "count": 20, "purpose": "设置现场警戒及交通引导"},
        ],
        "medium": [
            {"name": "液压挖掘机", "model": "PC300", "count": 1, "purpose": "清理滑坡土方及危石"},
            {"name": "轮式装载机", "model": "ZL50", "count": 1, "purpose": "转运渣土及散落物"},
            {"name": "自卸运输车", "model": "东风天龙", "count": 4, "purpose": "外运滑坡弃方"},
            {"name": "液压破碎锤", "model": "HB30G", "count": 1, "purpose": "破碎大块危岩"},
            {"name": "警示标志牌", "model": "国标反光", "count": 30, "purpose": "设置现场警戒及交通引导"},
            {"name": "移动照明灯组", "model": "LED-1000W", "count": 2, "purpose": "夜间作业照明保障"},
        ],
        "large": [
            {"name": "液压挖掘机", "model": "PC360", "count": 2, "purpose": "清理大规模滑坡土方及危石"},
            {"name": "轮式装载机", "model": "ZL50", "count": 2, "purpose": "转运渣土及散落物"},
            {"name": "自卸运输车", "model": "东风天龙", "count": 6, "purpose": "外运滑坡弃方"},
            {"name": "液压破碎锤", "model": "HB40G", "count": 2, "purpose": "破碎大块危岩"},
            {"name": "警示标志牌", "model": "国标反光", "count": 50, "purpose": "设置现场警戒及交通引导"},
            {"name": "移动照明灯组", "model": "LED-1000W", "count": 4, "purpose": "夜间作业照明保障"},
            {"name": "边坡锚杆钻机", "model": "MGJ-50", "count": 1, "purpose": "边坡加固钻孔施工"},
        ],
    },
    "flood": {
        "small": [
            {"name": "移动泵车", "model": "WQ1000-15", "count": 1, "purpose": "道路积水快速抽排"},
            {"name": "柴油发电机组", "model": "GF-50kW", "count": 1, "purpose": "为泵车及照明提供电力"},
            {"name": "防汛沙袋", "model": "聚丙烯编织", "count": 200, "purpose": "筑堤挡水及围堰导流"},
            {"name": "耐磨抽水管", "model": "DN200", "count": 50, "purpose": "泵车进水及排水管路敷设"},
        ],
        "medium": [
            {"name": "移动泵车", "model": "WQ1000-15", "count": 2, "purpose": "道路积水快速抽排"},
            {"name": "柴油发电机组", "model": "GF-50kW", "count": 2, "purpose": "为泵车及照明提供电力"},
            {"name": "防汛沙袋", "model": "聚丙烯编织", "count": 500, "purpose": "筑堤挡水及围堰导流"},
            {"name": "耐磨抽水管", "model": "DN200", "count": 100, "purpose": "泵车进水及排水管路敷设"},
            {"name": "移动照明灯组", "model": "LED-1000W", "count": 2, "purpose": "夜间作业照明保障"},
        ],
        "large": [
            {"name": "移动泵车", "model": "WQ1000-15", "count": 3, "purpose": "道路积水快速抽排"},
            {"name": "柴油发电机组", "model": "GF-100kW", "count": 3, "purpose": "为泵车及照明提供大功率电力"},
            {"name": "防汛沙袋", "model": "聚丙烯编织", "count": 1000, "purpose": "筑堤挡水及围堰导流"},
            {"name": "耐磨抽水管", "model": "DN250", "count": 200, "purpose": "泵车进水及排水管路敷设"},
            {"name": "移动照明灯组", "model": "LED-1000W", "count": 4, "purpose": "夜间作业照明保障"},
            {"name": "应急冲锋舟", "model": "RH-380", "count": 2, "purpose": "深水区人员物资运送及搜救"},
        ],
    },
    "subsidence": {
        "small": [
            {"name": "地质雷达", "model": "SIR-4000", "count": 1, "purpose": "探测地下空洞范围及深度"},
            {"name": "高压注浆机", "model": "ZJB-6", "count": 1, "purpose": "向地下空洞注入水泥浆液"},
            {"name": "普通硅酸盐水泥", "model": "P.O 42.5", "count": 20, "purpose": "注浆填充材料（单位：吨）"},
            {"name": "全站仪", "model": "南方NTS-362R", "count": 1, "purpose": "精确测量塌陷范围及沉降监测"},
        ],
        "medium": [
            {"name": "地质雷达", "model": "SIR-4000", "count": 1, "purpose": "探测地下空洞范围及深度"},
            {"name": "高压注浆机", "model": "ZJB-6", "count": 2, "purpose": "向地下空洞注入水泥浆液"},
            {"name": "普通硅酸盐水泥", "model": "P.O 42.5", "count": 40, "purpose": "注浆填充材料（单位：吨）"},
            {"name": "全站仪", "model": "南方NTS-362R", "count": 1, "purpose": "精确测量塌陷范围及沉降监测"},
            {"name": "振动压路机", "model": "XS263J", "count": 1, "purpose": "注浆后路基压实"},
            {"name": "路面切割机", "model": "QG-800", "count": 1, "purpose": "切割破损路面边界"},
        ],
        "large": [
            {"name": "地质雷达", "model": "SIR-4000", "count": 1, "purpose": "探测地下空洞范围及深度"},
            {"name": "高压注浆机", "model": "ZJB-6", "count": 3, "purpose": "向地下空洞注入水泥浆液"},
            {"name": "普通硅酸盐水泥", "model": "P.O 42.5", "count": 80, "purpose": "注浆填充材料（单位：吨）"},
            {"name": "全站仪", "model": "南方NTS-362R", "count": 2, "purpose": "精确测量塌陷范围及沉降监测"},
            {"name": "振动压路机", "model": "XS263J", "count": 1, "purpose": "注浆后路基压实"},
            {"name": "路面切割机", "model": "QG-800", "count": 1, "purpose": "切割破损路面边界"},
            {"name": "沥青摊铺机", "model": "RP903", "count": 1, "purpose": "路面面层重新摊铺"},
        ],
    },
}

# ============================================================
# 规则库：工序流程模板
# ============================================================
PROCEDURE_RULES = {
    "landslide": {
        "small": [
            {"step": 1, "name": "现场勘察", "duration": "1小时", "description": "评估滑坡方量、范围及边坡稳定性，确定作业方案", "requirements": "安全员先入场，确认无二次滑坡风险后方可展开"},
            {"step": 2, "name": "交通管制", "duration": "0.5小时", "description": "设置警示标识、反光锥桶，实施单幅封闭或半幅通行", "requirements": "交警及路政部门协同配合"},
            {"step": 3, "name": "清障作业", "duration": "3小时", "description": "挖掘机配合装载机清理滑坡土方、危石及倒伏树木", "requirements": "自上而下分层清理，严禁底部掏挖"},
            {"step": 4, "name": "路面修复", "duration": "2小时", "description": "清除路面残留泥砂，修复局部破损路面", "requirements": "清障完成后进行"},
            {"step": 5, "name": "通车验收", "duration": "0.5小时", "description": "检查路面清洁度、标线完整性，确认具备通行条件", "requirements": "指挥员及安全员联合验收"},
        ],
        "medium": [
            {"step": 1, "name": "现场勘察", "duration": "1小时", "description": "评估滑坡方量、范围及边坡稳定性，确定作业方案", "requirements": "安全员先入场，确认无二次滑坡风险后方可展开"},
            {"step": 2, "name": "交通管制", "duration": "1小时", "description": "设置警示标识、反光锥桶，实施半幅封闭或远端分流", "requirements": "交警及路政部门协同配合，设置远端分流点"},
            {"step": 3, "name": "清障作业", "duration": "6小时", "description": "挖掘机配合装载机清理滑坡土方、危石及倒伏树木，自卸车外运", "requirements": "自上而下分层清理，严禁底部掏挖，夜间作业需照明保障"},
            {"step": 4, "name": "边坡防护", "duration": "4小时", "description": "对裸露边坡进行临时支护或铺设防护网", "requirements": "清障完成后对不稳定坡面进行处理"},
            {"step": 5, "name": "路面修复", "duration": "3小时", "description": "清除路面残留泥砂，修复破损路面，恢复标线", "requirements": "边坡防护完成后进行"},
            {"step": 6, "name": "通车验收", "duration": "1小时", "description": "检查路面平整度、标线完整性、边坡稳定性，确认具备通行条件", "requirements": "指挥员及安全员联合验收，必要时邀请地质专家"},
        ],
        "large": [
            {"step": 1, "name": "现场勘察", "duration": "2小时", "description": "全面评估滑坡方量、范围、地质构造及边坡稳定性，制定详细作业方案", "requirements": "安全员先入场，地质专家参与评估，确认无二次滑坡风险后方可展开"},
            {"step": 2, "name": "交通管制", "duration": "2小时", "description": "设置警示标识、反光锥桶，实施全幅封闭及远端分流，必要时协调绕行路线", "requirements": "交警、路政及导航平台协同配合，发布绕行提示"},
            {"step": 3, "name": "清障作业", "duration": "12小时", "description": "多台挖掘机配合装载机大规模清理滑坡土方、危石及倒伏树木，自卸车外运", "requirements": "自上而下分层清理，严禁底部掏挖，24小时轮班作业，夜间照明保障"},
            {"step": 4, "name": "边坡防护", "duration": "8小时", "description": "对裸露边坡进行锚杆加固、喷浆护坡或铺设主动防护网", "requirements": "清障完成后对不稳定坡面进行永久加固处理"},
            {"step": 5, "name": "路面修复", "duration": "6小时", "description": "清除路面残留泥砂，修复大面积破损路面，重新施划标线", "requirements": "边坡防护完成后进行，需达到设计承载力"},
            {"step": 6, "name": "通车验收", "duration": "2小时", "description": "全面检查路面平整度、标线完整性、边坡稳定性及排水系统，确认具备通行条件", "requirements": "指挥员、安全员及地质专家联合验收，必要时进行荷载试验"},
        ],
    },
    "flood": {
        "small": [
            {"step": 1, "name": "现场勘察", "duration": "0.5小时", "description": "评估积水深度、范围及排水条件，确定泵车布置位置", "requirements": "安全员先入场，确认无触电风险后方可展开"},
            {"step": 2, "name": "交通管制", "duration": "0.5小时", "description": "设置警示标识、反光锥桶，封闭涉水路段", "requirements": "交警及路政部门协同配合"},
            {"step": 3, "name": "排水作业", "duration": "2小时", "description": "敷设抽水管路，启动移动泵车进行积水抽排", "requirements": "电工确认供电安全后方可启动设备"},
            {"step": 4, "name": "清淤疏通", "duration": "1小时", "description": "清理排水沟、雨水篦子及管道口堵塞物", "requirements": "水位下降至安全高度后进行"},
            {"step": 5, "name": "路面冲洗", "duration": "1小时", "description": "高压冲洗路面淤泥及垃圾，恢复路面清洁", "requirements": "清淤完成后进行"},
            {"step": 6, "name": "通车验收", "duration": "0.5小时", "description": "检查路面干燥度、排水系统畅通情况，确认具备通行条件", "requirements": "指挥员及安全员联合验收"},
        ],
        "medium": [
            {"step": 1, "name": "现场勘察", "duration": "1小时", "description": "评估积水深度、范围及排水条件，确定泵车布置位置及排水走向", "requirements": "安全员先入场，确认无触电风险后方可展开"},
            {"step": 2, "name": "交通管制", "duration": "1小时", "description": "设置警示标识、反光锥桶，封闭涉水路段，实施远端分流", "requirements": "交警及路政部门协同配合，设置远端分流点"},
            {"step": 3, "name": "排水作业", "duration": "4小时", "description": "敷设多条抽水管路，启动多台移动泵车进行大面积积水抽排", "requirements": "电工确认供电安全后方可启动设备，夜间作业需照明保障"},
            {"step": 4, "name": "清淤疏通", "duration": "2小时", "description": "清理排水沟、雨水篦子、管道口及涵洞堵塞物", "requirements": "水位下降至安全高度后进行"},
            {"step": 5, "name": "路面冲洗", "duration": "1小时", "description": "高压冲洗路面淤泥及垃圾，恢复路面清洁", "requirements": "清淤完成后进行"},
            {"step": 6, "name": "设施检修", "duration": "2小时", "description": "检查排水泵井、管道、井盖等排水设施完好性", "requirements": "路面冲洗完成后进行"},
            {"step": 7, "name": "通车验收", "duration": "1小时", "description": "检查路面干燥度、排水系统畅通情况及设施完好性，确认具备通行条件", "requirements": "指挥员及安全员联合验收"},
        ],
        "large": [
            {"step": 1, "name": "现场勘察", "duration": "2小时", "description": "全面评估积水深度、范围、周边水系及排水条件，制定分区域排水方案", "requirements": "安全员先入场，水利及市政专家参与评估，确认无触电及决堤风险后方可展开"},
            {"step": 2, "name": "交通管制", "duration": "2小时", "description": "设置警示标识、反光锥桶，大范围封闭涉水路段，协调多级远端分流及绕行路线", "requirements": "交警、路政、导航平台及公交部门协同配合，发布绕行提示及公交调整信息"},
            {"step": 3, "name": "排水作业", "duration": "8小时", "description": "大规模敷设抽水管路，启动多台大功率移动泵车进行分区域积水抽排", "requirements": "电工确认供电安全后方可启动设备，24小时轮班作业，夜间照明保障"},
            {"step": 4, "name": "清淤疏通", "duration": "4小时", "description": "全面清理排水沟、雨水篦子、管道口、涵洞及河道堵塞物", "requirements": "水位下降至安全高度后进行"},
            {"step": 5, "name": "路面冲洗", "duration": "2小时", "description": "高压冲洗路面淤泥及垃圾，恢复路面清洁", "requirements": "清淤完成后进行"},
            {"step": 6, "name": "设施检修", "duration": "4小时", "description": "全面检修排水泵井、管道、井盖、泵站等排水设施，修复损坏设施", "requirements": "路面冲洗完成后进行"},
            {"step": 7, "name": "通车验收", "duration": "2小时", "description": "全面检查路面干燥度、排水系统畅通情况、设施完好性及周边水系稳定，确认具备通行条件", "requirements": "指挥员、安全员及市政专家联合验收"},
        ],
    },
    "subsidence": {
        "small": [
            {"step": 1, "name": "现场勘察", "duration": "1小时", "description": "评估塌陷范围、深度及周边道路通行影响，确定作业区域", "requirements": "安全员先入场，确认塌陷区周边稳定后方可展开"},
            {"step": 2, "name": "交通管制", "duration": "0.5小时", "description": "设置警示标识、反光锥桶，封闭塌陷路段", "requirements": "交警及路政部门协同配合"},
            {"step": 3, "name": "地质探测", "duration": "2小时", "description": "使用地质雷达探测地下空洞范围、深度及分布", "requirements": "交通管制完成后进行，探测区域需覆盖塌陷区周边5米"},
            {"step": 4, "name": "注浆填充", "duration": "3小时", "description": "钻孔并注入水泥浆液填充地下空洞，提升地基承载力", "requirements": "地质探测完成后，按设计孔位及注浆量施工"},
            {"step": 5, "name": "压实养护", "duration": "4小时", "description": "注浆后对路基进行压实处理，并进行初期养护", "requirements": "注浆初凝后方可进行压实"},
            {"step": 6, "name": "通车验收", "duration": "0.5小时", "description": "测量沉降变化，检查路面平整度，确认具备通行条件", "requirements": "指挥员及测量员联合验收，沉降速率达标后方可开放交通"},
        ],
        "medium": [
            {"step": 1, "name": "现场勘察", "duration": "1小时", "description": "评估塌陷范围、深度及周边道路通行影响，确定作业区域", "requirements": "安全员先入场，确认塌陷区周边稳定后方可展开"},
            {"step": 2, "name": "交通管制", "duration": "1小时", "description": "设置警示标识、反光锥桶，封闭塌陷路段，实施远端分流", "requirements": "交警及路政部门协同配合，设置远端分流点"},
            {"step": 3, "name": "地质探测", "duration": "3小时", "description": "使用地质雷达全面探测地下空洞范围、深度及分布，评估路基病害", "requirements": "交通管制完成后进行，探测区域需覆盖塌陷区周边10米"},
            {"step": 4, "name": "注浆填充", "duration": "6小时", "description": "钻孔并注入水泥浆液填充地下空洞，提升地基承载力，必要时进行多层注浆", "requirements": "地质探测完成后，按设计孔位及注浆量施工，夜间作业需照明保障"},
            {"step": 5, "name": "压实养护", "duration": "6小时", "description": "注浆后对路基进行分层压实处理，并进行养护", "requirements": "注浆初凝后方可进行压实，达到设计压实度"},
            {"step": 6, "name": "路面修复", "duration": "4小时", "description": "切割破损路面边界，重新铺设基层及面层，恢复标线", "requirements": "路基压实度达标后方可进行路面修复"},
            {"step": 7, "name": "通车验收", "duration": "1小时", "description": "测量沉降变化，检查路面平整度、标线完整性，确认具备通行条件", "requirements": "指挥员、测量员及安全员联合验收，沉降速率达标后方可开放交通"},
        ],
        "large": [
            {"step": 1, "name": "现场勘察", "duration": "2小时", "description": "全面评估塌陷范围、深度、地质构造及周边道路通行影响，制定详细处置方案", "requirements": "安全员先入场，地质专家参与评估，确认塌陷区周边稳定后方可展开"},
            {"step": 2, "name": "交通管制", "duration": "2小时", "description": "设置警示标识、反光锥桶，大范围封闭塌陷路段，协调多级远端分流及绕行路线", "requirements": "交警、路政、导航平台及公交部门协同配合，发布绕行提示"},
            {"step": 3, "name": "地质探测", "duration": "6小时", "description": "使用地质雷达全面探测地下空洞范围、深度及分布，配合钻探验证，评估路基病害", "requirements": "交通管制完成后进行，探测区域需覆盖塌陷区周边20米"},
            {"step": 4, "name": "注浆填充", "duration": "12小时", "description": "大规模钻孔并注入水泥浆液填充地下空洞，提升地基承载力，进行多层多点注浆", "requirements": "地质探测完成后，按设计孔位及注浆量施工，24小时轮班作业，夜间照明保障"},
            {"step": 5, "name": "压实养护", "duration": "12小时", "description": "注浆后对路基进行分层压实处理，并进行充分养护，确保路基强度恢复", "requirements": "注浆初凝后方可进行压实，达到设计压实度及弯沉值"},
            {"step": 6, "name": "路面修复", "duration": "8小时", "description": "切割破损路面边界，重新铺设基层及面层，沥青摊铺机摊铺，恢复标线", "requirements": "路基压实度及弯沉值达标后方可进行路面修复"},
            {"step": 7, "name": "通车验收", "duration": "2小时", "description": "全面测量沉降变化，检查路面平整度、标线完整性及路基强度，确认具备通行条件", "requirements": "指挥员、测量员、安全员及地质专家联合验收，沉降速率及弯沉值达标后方可开放交通"},
        ],
    },
}

# ============================================================
# 辅助函数：解析时长字符串并计算总工时
# ============================================================
def _parse_duration(duration_str: str) -> float:
    """
    将中文时长字符串解析为小时数。
    支持格式："X小时"、"X h" 等。
    """
    duration_str = duration_str.strip()
    # 去除中文字符，保留数字和小数点
    num_str = ""
    for ch in duration_str:
        if ch.isdigit() or ch == ".":
            num_str += ch
    if num_str:
        return float(num_str)
    return 0.0


def _calculate_total_time(procedures: List[Dict[str, Any]]) -> str:
    """
    根据工序列表计算预计总工时，返回格式化字符串。
    """
    total_hours = sum(_parse_duration(p["duration"]) for p in procedures)
    if total_hours < 24:
        return f"预计总工时约 {total_hours} 小时"
    else:
        days = total_hours // 24
        hours = total_hours % 24
        if hours == 0:
            return f"预计总工时约 {int(days)} 天"
        else:
            return f"预计总工时约 {int(days)} 天 {int(hours)} 小时"


# ============================================================
# 主函数：智能方案生成
# ============================================================
def generate_template_plan(disaster_type: str, scale: str, location: str, road_info: str) -> Dict[str, Any]:
    """
    根据灾害类型、规模、位置及道路信息，通过规则匹配生成应急处置方案（降级方案）。

    参数:
        disaster_type (str): 灾害类型，可选值: landslide(滑坡)、flood(积水/洪涝)、subsidence(塌陷/沉降)
        scale (str): 灾害规模，可选值: small(小型)、medium(中型)、large(大型)
        location (str): 灾害发生位置描述
        road_info (str): 道路基本信息（等级、车道数、交通流量等）

    返回:
        dict: 包含以下键值的方案字典
            - personnel: 人员编组列表
            - equipment: 装备清单列表
            - procedures: 工序流程列表
            - estimated_time: 预计总工时字符串
            - metadata: 方案元数据（灾害类型、规模、位置等）
    """
    # 标准化输入参数
    disaster_type = disaster_type.lower().strip()
    scale = scale.lower().strip()

    # 参数校验
    valid_types = {"landslide", "flood", "subsidence"}
    valid_scales = {"small", "medium", "large"}

    if disaster_type not in valid_types:
        raise ValueError(f"不支持的灾害类型: {disaster_type}，仅支持: {valid_types}")
    if scale not in valid_scales:
        raise ValueError(f"不支持的灾害规模: {scale}，仅支持: {valid_scales}")

    # 规则匹配
    personnel = PERSONNEL_RULES[disaster_type][scale]
    equipment = EQUIPMENT_RULES[disaster_type][scale]
    procedures = PROCEDURE_RULES[disaster_type][scale]

    # 计算预计总工时
    estimated_time = _calculate_total_time(procedures)

    # 组装方案字典
    plan = {
        "source": "模板规则匹配",
        "personnel": personnel,
        "equipment": equipment,
        "procedures": procedures,
        "estimated_time": estimated_time,
        "safety_notes": ["作业前确认无二次灾害风险", "全程佩戴安全防护装备", "设置警戒区域并安排专人值守"],
        "metadata": {
            "disaster_type": disaster_type,
            "scale": scale,
            "location": location,
            "road_info": road_info,
            "version": "1.0",
            "source": "模板规则匹配",
        },
    }

    return plan


# ============================================================
# 主函数：调用 DeepSeek AI 生成方案，失败则降级到模板方案
# ============================================================
def generate_plan(disaster_type: str, scale: str, location: str, road_info: str) -> Dict[str, Any]:
    """
    调用 DeepSeek AI 生成详细抢险方案，失败则降级到模板方案。

    参数:
        disaster_type (str): 灾害类型
        scale (str): 灾害规模
        location (str): 灾害发生位置描述
        road_info (str): 道路基本信息

    返回:
        dict: 包含完整抢险方案的字典
    """
    try:
        user_message = f"""灾害信息：
- 灾害类型：{disaster_type}
- 灾害规模：{scale}
- 发生位置：{location}
- 道路信息：{road_info}
请生成详细的应急抢险方案。"""

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.7,
            max_tokens=2000,
            timeout=30,
        )

        content = response.choices[0].message.content.strip()

        # 尝试提取 JSON（处理可能的 markdown 代码块包裹）
        if content.startswith("```"):
            # 去除 markdown 代码块标记
            lines = content.split("\n")
            json_lines = []
            in_code_block = False
            for line in lines:
                if line.strip().startswith("```"):
                    in_code_block = not in_code_block
                    continue
                if in_code_block or not line.strip().startswith("```"):
                    json_lines.append(line)
            content = "\n".join(json_lines).strip()

        plan = json.loads(content)
        plan["source"] = "AI智能生成"
        plan["metadata"] = {
            "disaster_type": disaster_type,
            "scale": scale,
            "location": location,
            "road_info": road_info,
            "version": "2.0",
            "source": "AI智能生成(DeepSeek)",
        }
        return plan

    except Exception as e:
        # 降级到模板方案
        print(f"[plan_generator] DeepSeek API 调用失败: {e}")
        print("[plan_generator] 降级到模板规则匹配方案")
        return generate_template_plan(disaster_type, scale, location, road_info)
