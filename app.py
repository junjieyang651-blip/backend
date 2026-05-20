# -*- coding: utf-8 -*-
"""
app.py - Flask 主入口

智能公路应急方案生成系统后端服务。
提供方案生成、演练评估、仪表盘数据、天气、地震等 API 接口。
"""

import math
import time
import random
from datetime import datetime, timedelta

from flask import Flask, request, jsonify
from flask_cors import CORS

try:
    import requests as http_requests
    HTTP_AVAILABLE = True
except ImportError:
    HTTP_AVAILABLE = False

# 导入智能方案生成模块
from plan_generator import generate_plan

# 尝试导入演练评估模块（由其他同事实现，兼容缺失场景）
try:
    from rules_engine import run_evaluation, evaluate_drill
    RULES_ENGINE_AVAILABLE = True
except ImportError:
    try:
        from rules_engine import evaluate_drill
        RULES_ENGINE_AVAILABLE = True
        run_evaluation = None
    except ImportError:
        RULES_ENGINE_AVAILABLE = False
        evaluate_drill = None
        run_evaluation = None

# 创建 Flask 应用实例
app = Flask(__name__)

# 开启跨域资源共享（CORS），允许所有来源访问
CORS(app, resources={r"/api/*": {"origins": "*"}})


# ============================================================
# 数据缓存
# ============================================================
_weather_cache = {'data': None, 'timestamp': 0}
_earthquake_cache = {'data': None, 'timestamp': 0}


# ============================================================
# 数据生成函数
# ============================================================
def get_weather():
    """获取武隆实时天气，30分钟缓存（优先调用和风天气API，失败则模拟）。"""
    now = time.time()
    if _weather_cache['data'] and (now - _weather_cache['timestamp']) < 1800:
        return _weather_cache['data']

    weather = None

    # 尝试调用和风天气免费 API
    if HTTP_AVAILABLE:
        try:
            resp = http_requests.get(
                'https://devapi.qweather.com/v7/weather/now',
                params={'location': '107.77,29.35', 'lang': 'zh'},
                timeout=5
            )
            if resp.status_code == 200:
                d = resp.json()
                if d.get('code') == '200':
                    now_d = d['now']
                    weather = {
                        'temperature': float(now_d.get('temp', 18)),
                        'condition': now_d.get('text', '多云'),
                        'humidity': int(now_d.get('humidity', 72)),
                        'wind_speed': float(now_d.get('windSpeed', 3.2)),
                        'wind_dir': now_d.get('windDir', '东北风'),
                        'visibility': int(now_d.get('vis', 15)),
                        'aqi': 52,
                        'update_time': now_d.get('obsTime', time.strftime('%H:%M'))[-5:]
                    }
        except Exception:
            pass

    # 降级：基于真实气候特征的模拟天气（武隆5月）
    if weather is None:
        hour = time.localtime().tm_hour
        # 日变化：午后最热，凌晨最凉
        base_temp = 20 + 5 * math.sin((hour - 6) * math.pi / 12)
        rng = random.Random(int(now / 1800))  # 30分钟内保持相同随机种子
        weather = {
            'temperature': round(base_temp + rng.uniform(-1.5, 1.5), 1),
            'condition': rng.choice(['多云', '阴', '小雨', '多云转阴', '阵雨']),
            'humidity': rng.randint(62, 88),
            'wind_speed': round(rng.uniform(1.5, 8.0), 1),
            'wind_dir': rng.choice(['东北风', '东风', '南风', '西南风']),
            'visibility': rng.randint(8, 25),
            'aqi': rng.randint(35, 75),
            'update_time': time.strftime('%H:%M')
        }

    _weather_cache['data'] = weather
    _weather_cache['timestamp'] = now
    return weather


def get_earthquake_data():
    """获取重庆周边(28-31°N, 106-109°E)近30天地震数据，6小时缓存。"""
    now = time.time()
    if _earthquake_cache['data'] is not None and (now - _earthquake_cache['timestamp']) < 21600:
        return _earthquake_cache['data']

    earthquakes = []

    if HTTP_AVAILABLE:
        try:
            url = 'https://earthquake.usgs.gov/fdsnws/event/1/query'
            params = {
                'format': 'geojson',
                'minlatitude': 28,
                'maxlatitude': 31,
                'minlongitude': 106,
                'maxlongitude': 109,
                'minmagnitude': 1.0,
                'starttime': (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d'),
                'orderby': 'time',
                'limit': 20
            }
            resp = http_requests.get(url, params=params, timeout=10)
            data = resp.json()
            for f in data.get('features', []):
                props = f['properties']
                coords = f['geometry']['coordinates']
                earthquakes.append({
                    'magnitude': props['mag'],
                    'location': props.get('place', '重庆周边'),
                    'time': time.strftime('%Y-%m-%d %H:%M', time.localtime(props['time'] / 1000)),
                    'depth': round(coords[2], 1),
                    'lat': round(coords[1], 4),
                    'lon': round(coords[0], 4)
                })
        except Exception:
            pass

    # 如果网络不可用，返回历史典型数据作为示例
    if not earthquakes:
        earthquakes = [
            {'magnitude': 2.3, 'location': '重庆武隆县', 'time': '2025-04-22 03:41', 'depth': 8.0, 'lat': 29.35, 'lon': 107.77},
            {'magnitude': 1.8, 'location': '重庆彭水县', 'time': '2025-04-18 14:22', 'depth': 5.0, 'lat': 29.29, 'lon': 108.17},
            {'magnitude': 3.1, 'location': '重庆黔江区', 'time': '2025-04-10 09:05', 'depth': 12.0, 'lat': 29.53, 'lon': 108.77},
        ]

    _earthquake_cache['data'] = earthquakes
    _earthquake_cache['timestamp'] = now
    return earthquakes


def get_dashboard_data():
    """获取仪表盘面板数据（基于时间的确定性波动，同一时刻多次刷新值相同）。"""
    now = time.time()
    t = time.localtime()
    hour = t.tm_hour
    day_seed = int(now / 86400)   # 每天变化一次
    hour_seed = int(now / 3600)   # 每小时变化

    # 在岗率：工作日白天高，夜间/周末低
    is_workday = t.tm_wday < 5
    base_online_rate = 0.92 if (is_workday and 8 <= hour <= 18) else 0.75

    equip = {
        'excavator':  {'total': 8,  'online': max(1, round(8  * base_online_rate + 0.5))},
        'loader':     {'total': 12, 'online': max(1, round(12 * base_online_rate + 0.5))},
        'generator':  {'total': 15, 'online': max(1, round(15 * base_online_rate + 0.5))},
        'pump_truck': {'total': 6,  'online': max(1, round(6  * base_online_rate + 0.5))},
        'lighting':   {'total': 32, 'online': max(1, round(32 * base_online_rate + 0.5))}
    }
    # 总装备在线/维修/离线
    total_eq = sum(v['total'] for v in equip.values())
    online_eq = sum(v['online'] for v in equip.values())
    repair_eq = max(0, total_eq - online_eq - int(total_eq * 0.04))
    offline_eq = total_eq - online_eq - repair_eq

    # 月度趋势（近6月，使用 day_seed 保证每天数值稳定）
    monthly = [
        max(3, 8  + int(math.sin(day_seed - 5) * 3)),
        max(3, 5  + int(abs(math.sin(day_seed - 4)) * 4)),
        max(3, 11 + int(math.sin(day_seed - 3) * 3)),
        max(3, 7  + int(abs(math.cos(day_seed - 2)) * 4)),
        max(3, 14 + int(math.sin(day_seed - 1) * 3)),
        max(3, 9  + int(math.cos(day_seed) * 3))
    ]

    return {
        'road_overview': {
            'total_mileage': 1287.6,
            'bridges': 156,
            'tunnels': 43,
            'high_risk_sections': 28,
            'maintenance_staff': 352
        },
        'equipment': equip,
        'equipment_summary': {
            'total': total_eq,
            'online': online_eq,
            'repair': repair_eq,
            'offline': offline_eq
        },
        'response_metrics': {
            'avg_response_min': max(5, 12 + int(math.sin(hour_seed) * 3)),
            'team_arrival_min': max(20, 45 + int(math.sin(hour_seed * 1.3) * 8)),
            'half_clear_time': f"{2 + int(math.sin(day_seed) > 0)}h{max(0, 10 + int(math.cos(hour_seed) * 15))}m",
            'annual_drills': 24,
            'online_rate': round(base_online_rate * 100, 1)
        },
        'alerts_today': max(0, 2 + int(abs(math.sin(day_seed * 2.7)) * 3)),
        'monthly_trend': monthly,
        'update_time': time.strftime('%Y-%m-%d %H:%M:%S')
    }



# ============================================================
# 错误处理：全局异常捕获
# ============================================================
@app.errorhandler(Exception)
def handle_exception(error):
    """统一处理未捕获异常，返回 JSON 格式的错误信息。"""
    return jsonify({
        "success": False,
        "code": 500,
        "message": f"服务器内部错误: {str(error)}"
    }), 500


# ============================================================
# API 路由：智能方案生成
# ============================================================
@app.route("/api/generate-plan", methods=["POST"])
def api_generate_plan():
    """
    接收灾害信息，调用规则引擎生成应急处置方案。

    请求体 (JSON):
        {
            "disaster_type": "landslide",   // 灾害类型: landslide/flood/subsidence
            "scale": "large",               // 规模: small/medium/large
            "location": "K125+300 段",      // 灾害位置
            "road_info": "高速公路双向四车道" // 道路信息
        }

    响应 (JSON):
        {
            "success": true,
            "data": {
                "personnel": [...],
                "equipment": [...],
                "procedures": [...],
                "estimated_time": "...",
                "metadata": {...}
            }
        }
    """
    # 获取请求 JSON 数据
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({
            "success": False,
            "code": 400,
            "message": "请求体必须为 JSON 格式"
        }), 400

    # 校验必填字段
    required_fields = ["disaster_type", "scale", "location", "road_info"]
    missing = [f for f in required_fields if f not in data]
    if missing:
        return jsonify({
            "success": False,
            "code": 400,
            "message": f"缺少必填字段: {', '.join(missing)}"
        }), 400

    # 提取参数
    disaster_type = data.get("disaster_type")
    scale = data.get("scale")
    location = data.get("location")
    road_info = data.get("road_info")

    # 调用方案生成核心逻辑
    try:
        plan = generate_plan(disaster_type, scale, location, road_info)
    except ValueError as ve:
        return jsonify({
            "success": False,
            "code": 400,
            "message": str(ve)
        }), 400

    # 返回成功响应
    return jsonify({
        "success": True,
        "code": 200,
        "data": plan
    })


# ============================================================
# API 路由：演练评估（预留，由 rules_engine 同事实现）
# ============================================================
@app.route("/api/evaluate-drill", methods=["POST"])
def api_evaluate_drill():
    """
    接收演练数据，调用规则引擎进行评估打分。

    请求体 (JSON):
        {
            "drill_id": "DR2024001",
            "actions": [...],
            "timestamps": {...}
        }

    响应 (JSON):
        {
            "success": true,
            "data": {
                "score": 92.5,
                "details": [...]
            }
        }
    """
    if not RULES_ENGINE_AVAILABLE:
        return jsonify({
            "success": False,
            "code": 503,
            "message": "演练评估模块尚未就绪，请稍后重试"
        }), 503

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({
            "success": False,
            "code": 400,
            "message": "请求体必须为 JSON 格式"
        }), 400

    # 提取用户自定义参数（可覆盖演练日志中的 metrics 值）
    custom_params = data.pop("custom_params", None)

    # 调用 rules_engine 的评估函数
    try:
        if run_evaluation is not None:
            # 优先使用统一入口（含 AI 评分 + 降级逻辑）
            result = run_evaluation(data, custom_params=custom_params)
        else:
            # 降级：仅规则引擎
            result = evaluate_drill(data)
    except Exception as e:
        return jsonify({
            "success": False,
            "code": 500,
            "message": f"评估过程出错: {str(e)}"
        }), 500

    return jsonify({
        "success": True,
        "code": 200,
        "data": result
    })


# ============================================================
# API 路由：仪表盘数据
# ============================================================
@app.route('/api/dashboard-data', methods=['GET'])
def api_dashboard_data():
    """返回仪表盘面板数据（基于时间确定性波动）。"""
    return jsonify({'success': True, 'code': 200, 'data': get_dashboard_data()})


# ============================================================
# API 路由：天气数据
# ============================================================
@app.route('/api/weather', methods=['GET'])
def api_weather():
    """返回武隆区实时天气（30分钟缓存）。"""
    return jsonify({'success': True, 'code': 200, 'data': get_weather()})


# ============================================================
# API 路由：地震数据
# ============================================================
@app.route('/api/earthquakes', methods=['GET'])
def api_earthquakes():
    """返回重庆周边近30天地震数据（6小时缓存）。"""
    return jsonify({'success': True, 'code': 200, 'data': get_earthquake_data()})


# ============================================================
# 健康检查接口
# ============================================================
@app.route("/api/health", methods=["GET"])
def api_health():
    """服务健康状态检查。"""
    return jsonify({
        "success": True,
        "code": 200,
        "message": "服务运行正常",
        "modules": {
            "plan_generator": True,
            "rules_engine": RULES_ENGINE_AVAILABLE,
            "dashboard_data": True,
            "weather": True,
            "earthquakes": True
        }
    })


# ============================================================
# 应用入口
# ============================================================
if __name__ == "__main__":
    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
