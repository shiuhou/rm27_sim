"""Read-only FPV overlays and instruments for recorded PX4 telemetry."""
import base64
from html import escape

import cv2
import numpy as np


def camera_html(rgb, snapshot, annotations=True):
    """Preserve native image pixels/aspect; annotations live in a separate layer."""
    height, width = rgb.shape[:2]
    ok, encoded = cv2.imencode('.png', rgb[:, :, ::-1])
    if not ok:
        raise RuntimeError('could not encode original FPV pixels')
    payload = base64.b64encode(encoded).decode('ascii')
    detection = snapshot['detection']
    label = '無本幀偵測記錄' if detection is None else escape(detection['status'])
    overlay = ''
    if annotations and detection and detection['confirmed']:
        x, y, w, h = detection['bbox']
        u, v = detection['center']
        # Rectangles describe pixel edges; source coordinates describe centers.
        # The original detector box stays exact. A larger ring aids visibility.
        overlay = f'''<svg data-testid="detection-overlay" viewBox="0 0 {width} {height}"
          style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none"
          xmlns="http://www.w3.org/2000/svg">
          <rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="#50ff82" stroke-width="1"/>
          <circle cx="{u+.5}" cy="{v+.5}" r="{max(w,h)/2+6}" fill="none" stroke="#50ff82" stroke-width="1"/>
          <text x="{max(6,min(width-112,x))}" y="{max(14,y-12)}" fill="#50ff82"
            stroke="#091713" stroke-width="2" paint-order="stroke" font-family="monospace" font-size="12">GREEN · #{snapshot['source_sequence']}</text>
        </svg>'''
    command = snapshot['command']
    if command is None:
        command_text = '此時沒有可核對的已送出指令記錄'
        command_detail = '顯示記錄值；不從軌跡推算指令'
    else:
        n, e, d = command['position_ned_m']
        yaw = np.rad2deg(command['yaw_rad'])
        command_text = f'N {n:+.3f} · E {e:+.3f} · D {d:+.3f} m<br>YAW {yaw:+.2f}°'
        source = command['source_identity']
        source_label = f'{source[0]}:{source[1]}' if source else '無'
        fresh = '新鮮觀測' if command['observation_fresh'] else '保持指令／觀測過期'
        if command.get('command_origin') == 'fixed_waypoint':
            source_label, fresh = '預設航線', '固定航點／無影像回授'
        command_detail = (f"t={command['timestamp_ns']/1e9:.3f}s · 距本幀 {command['age_ms']:.0f} ms"
                          f'<br>來源影格 {source_label} · {fresh}')
    command_panel = f'''<div data-testid="sent-command" style="position:absolute;left:12px;top:12px;
       max-width:86%;padding:10px 13px;background:#07131de6;border:1px solid #334b60;
       border-radius:8px;color:#ecf5ff;font:13px/1.65 ui-monospace,monospace">
       <div style="font-size:11px;color:#82d7ef">送往 PX4 · POSITION NED + YAW</div>
       <div>{command_text}</div><div style="font-size:10px;color:#bdcbd8">{command_detail}</div>
       <div style="font-size:10px;color:#93a7b8">本機 UDP 送出完成；非飛控 ACK</div></div>''' if annotations else ''
    return f'''<div style="font-family:system-ui,sans-serif;color:#e5edf6">
      <div style="display:flex;justify-content:space-between;padding:8px 4px;font-size:12px">
        <b>機載 FPV · 原始 RGB</b><span>錄製的 SITL · t={snapshot['time_s']:.3f}s · #{snapshot['source_sequence']}</span></div>
      <div data-testid="fpv" style="position:relative;line-height:0;background:#05090d;border-radius:8px;overflow:hidden">
        <img data-testid="original-rgb" alt="Original body-mounted camera RGB" width="{width}" height="{height}"
          src="data:image/png;base64,{payload}" style="display:block;width:100%;height:auto;aspect-ratio:{width}/{height}"/>
        {overlay}{command_panel}
      </div><div style="padding:10px 4px;color:#a9bdcc;font-size:12px;line-height:1.6">
        <span data-testid="detection-status">本幀偵測：{label}</span> · {width} × {height} · 保持原始比例<br>
        標記來自同一張影像的實際偵測；位置／姿態／已送出指令取曝光時刻之前的記錄。
      </div></div>'''


def _instrument(attitude):
    if attitude is None:
        return '<div style="height:210px;display:grid;place-items:center;background:#14212e;color:#a9bdcc">姿態資料缺失或過期</div>'
    roll, pitch, yaw = attitude
    ladder = ''.join(f'<path d="M {-30 if degree%20 else -55} {-degree*2} H {30 if degree%20 else 55}"/>'
                     f'<text x="-67" y="{-degree*2+4}">{degree:+d}</text>'
                     for degree in range(-40, 41, 10) if degree)
    ticks = ''.join(f'<g transform="rotate({degree})"><path d="M 0 -94 V -102"/>'
                    f'</g>' for degree in (-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60))
    return f'''<svg data-testid="attitude" data-roll="{roll}" data-pitch="{pitch}" data-yaw="{yaw}"
      viewBox="0 0 340 240" style="display:block;width:100%;border-radius:10px;background:#14212e"
      xmlns="http://www.w3.org/2000/svg" role="img" aria-label="PX4 artificial horizon">
      <defs><clipPath id="attitude-clip"><rect width="340" height="240" rx="10"/></clipPath></defs>
      <g clip-path="url(#attitude-clip)">
        <g transform="translate(170 120) rotate({-roll}) translate(0 {pitch*2})">
          <rect x="-500" y="-700" width="1000" height="700" fill="#428bd1"/>
          <rect x="-500" y="0" width="1000" height="700" fill="#202c3e"/>
          <path d="M -500 0 H 500" stroke="white" stroke-width="2"/>
          <g stroke="#8ae4ff" fill="#d5f4ff" font-family="monospace" font-size="11" stroke-width=".6">{ladder}</g>
        </g>
        <g transform="translate(170 120)" stroke="white" fill="none">{ticks}
          <path d="M -55 0 H -17 V 6 M 17 6 V 0 H 55" stroke="#ffd26b" stroke-width="3"/>
          <circle r="3" stroke="#ffd26b" stroke-width="2"/>
        </g>
        <path d="M 170 22 L 164 34 H 176 Z" fill="#ffd26b"/>
        <rect x="123" y="208" width="94" height="26" rx="5" fill="#07131de6"/>
        <text x="170" y="226" fill="#8ae4ff" text-anchor="middle" font-family="monospace" font-size="13">HDG {yaw%360:05.1f}°</text>
      </g></svg>'''


def telemetry_html(snapshot):
    state = snapshot['state']
    attitude, position, velocity = state['attitude'], state['position'], state['velocity']
    def card(label, value, unit=''):
        return f'<div style="background:#1b2939;border-radius:8px;padding:10px;text-align:center"><small style="color:#a9bdcc">{label}</small><div style="font:19px/1.6 ui-monospace,monospace">{value}<small>{unit}</small></div></div>'
    angles = ''.join(card(name, '—' if attitude is None else f'{attitude[i]:+.1f}', '°')
                     for i, name in enumerate(('ROLL', 'PITCH', 'YAW')))
    speed = '—' if velocity is None else f'{np.linalg.norm(velocity):.2f}'
    altitude = '—' if position is None else f'{-position[2]:+.2f}'
    armed = '未知' if state['armed'] is None else ('ARMED' if state['armed'] else 'DISARMED')
    mode = escape(state['mode'] or '模式未知')
    motors = state['motors']
    bars = ''
    for i in range(4):
        value = None if motors is None else motors[i]
        label = '—' if value is None else f'{value*100:.1f}%'
        width = 0 if value is None else float(np.clip(value*100, 0, 100))
        bars += (f'<div style="display:flex;gap:8px;align-items:center;margin:6px 0;font:12px monospace">'
                 f'<span>M{i+1}</span><div style="flex:1;background:#263747;border-radius:4px">'
                 f'<div style="width:{width}%;height:7px;background:#56d7c3;border-radius:4px"></div></div>'
                 f'<span style="width:52px;text-align:right">{label}</span></div>')
    ages = ' · '.join(f'{name} {value:.0f}ms' for name, value in state['ages_ms'].items()) or '尚無遙測'
    return f'''<section data-testid="telemetry" style="font-family:system-ui,sans-serif;color:#e5edf6;line-height:1.5">
       <div style="font-size:11px;color:#89d9f3;margin:8px 0">PX4 SITL 遙測回放 · 非實機即時連線</div>
       <div style="display:flex;justify-content:space-between;margin:8px 0"><b>{mode} · {armed}</b><span>{escape(snapshot['phase'])}</span></div>
       {_instrument(attitude)}
       <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin:8px 0">{angles}</div>
       <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:6px">{card('速度',speed,' m/s')}{card('高度・相對 PX4 原點',altitude,' m')}</div>
       <div style="font-size:11px;color:#a9bdcc;margin-top:12px">SITL 馬達輸出・歸一化通道，非 RPM</div>{bars}
       <div style="font-size:10px;color:#91a8bc;word-break:break-word;margin-top:10px">資料年齡：{ages}<br>
       姿態／位置超過 300 ms、心跳超過 1 s 顯示缺失。沒有用仿真真值補成飛控遙測。</div>
    </section>'''
