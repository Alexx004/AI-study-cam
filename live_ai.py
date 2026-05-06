import time
import numpy as np
import cv2
from flask import Flask, Response, request, jsonify
from ultralytics import YOLO

# Αρχικοποιούμε τον Web Server και το ΑΙ
#ksekinai o web server
app = Flask(__name__, static_folder='static') # Dilwnoume to fakelo static gia tis eikones mas
#fortonete o egkefalos
model = YOLO("yolov8n_ncnn_model")
#anigi i sindesi me tin camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  #kratai last kare
# Μειώνουμε λίγο την ανάλυση για να τρέχει πιο ομαλά (Live)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# --- GLOBAL METAVLITES GIA TO WEB INTERFACE ---
heatmap_enabled = True
heatmap_alpha = 0.4
dot_enabled = True

# --- NEES METAVLITES GIA TA MODES ---
current_mode = "OBSERVE" 
study_end_time = None

# --- GLOBAL METAVLITES GIA TO VIRTUAL PET ---
gojira_hp = 100
gojira_xp = 0
gojira_level = 1
last_tick_time = time.time()

global_alarm_trigger = False
global_alarm_message = ""

def generate_frames():
    global heatmap_enabled, heatmap_alpha, dot_enabled
    global global_alarm_trigger, global_alarm_message
    global current_mode, study_end_time
    global gojira_hp, gojira_xp, gojira_level, last_tick_time
    
    session_start_time = None
    sitting_time = 0
    history_xronou = [] 
    
    away_start_time = None
    phone_start_time = None
    
    heatmap_matrix = np.zeros((480, 640), dtype=np.float32)
    
    while True:
        #travame 1 kare apo ti usb
        success, frame = cap.read()
        #in case of failure
        if not success:
            break
        else: #I ANAGNORISI
            
            # An eimaste sto OFF Mode, kleinei i kamera
            if current_mode == "OFF":
                blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank_frame, "CAMERA OFF / STANDBY MODE", (100, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                ret, buffer = cv2.imencode('.jpg', blank_frame) 
                frame_bytes = buffer.tobytes() 
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n') 
                time.sleep(0.5) 
                continue

            # 1. Το AI αναλύει το καρέ ΜΕ ΜΝΗΜΗ (Tracker)
            results = model.track(frame, persist=True, tracker="custom_tracker.yaml", verbose=False) #model.track anti na tou poume ti vlepis tou leme parakoloutha auta pou vlepis
            #persist=true i entoli minimis.leei sto ai thimisou ti ides sto proigoumeno xxiliosto gi a na kserispios ime.. to custom_trucker ine to diko mou arxio rithmiseon

            # Ξεκινάμε με το καθαρό καρέ για να ζωγραφίσουμε πάνω του
            annotated_frame = frame.copy()
            is_inside = -1 #theoroume oti den imaste sti zoni
            phone_detected = False 
            
            zone_points = np.array([
                [30, 30],   [610, 30],  [610, 450], [30, 450]   
            ], np.int32)
            #zero_points dimiourgi mathimatika pinaka me 4 karftitses.to np.int32 apla its making sure oti ine akeraio
            #to isCloses=True simeni i entoli tis OpenCv perni tis 4 karfitses kai travai grammes metaksi tous
            cv2.polylines(annotated_frame, [zone_points], isClosed=True, color=(255, 0, 0), thickness=2)
            
            for result in results:
                boxes = result.boxes #apomononi tis geometries plirofories ( koutia giro apo to antikemeno)
                if boxes.id is not None: #elegxos an vri kapio alla o tracker den prolave  na doso noumero to programa tha krasari an prospathisoume na to diavasoume. edo tou leei proxoro...
                    bboxes = boxes.xyxy.cpu().numpy() # to .cpu().numpy() perni auta ta mpolioploka maths kai ta metatrepi se aples liste arithmon pou mporoume na diavasoume apo python
                    classes = boxes.cls.cpu().numpy()
                    ids = boxes.id.cpu().numpy().astype(int)

                    # i zip enoni oles tis litourgies oste na diavazoume ton athropo 1
                    for bbox, cls, obj_id in zip(bboxes, classes, ids):
                        if int(cls) == 0:  
                            x1, y1, x2, y2 = map(int, bbox) # oenioume tis sintetagmenes tou koutiou(pano aristeri kai kato desksia gonia) to map(int) kovi ta dekadika psifia giati stis othoness den iparx...
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2) #zografisi to orthonia
                            cv2.putText(annotated_frame, f"Person ID: {obj_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2) #grafi to keimeno me to ID
                            
                            cx = (x1 + x2) // 2 #mesos oros
                            cy = (y1 + y2) // 2

                            if dot_enabled:
                                cv2.circle(annotated_frame, (cx, cy), 5, (0, 0, 255), -1) #yo -1 simeni oti i telia tha ine gemati xromata

                            is_inside = cv2.pointPolygonTest(zone_points, (cx, cy), False)
                            cv2.circle(heatmap_matrix, (cx, cy), 20, 1, -1)
                        
                        elif int(cls) == 67:
                            phone_detected = True
                            px1, py1, px2, py2 = map(int, bbox)
                            cv2.rectangle(annotated_frame, (px1, py1), (px2, py2), (255, 0, 255), 2)
                            cv2.putText(annotated_frame, "PHONE", (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

            trigger = False
            msg = ""

            if current_mode == "STUDY":
                if study_end_time is not None:
                    rem_time = int(study_end_time - time.time())
                    if rem_time <= 0:
                        current_mode = "OBSERVE"
                        trigger = True
                        msg = "STUDY SESSION COMPLETE! WELL DONE!"
                        study_end_time = None
                    else:
                        mins, secs = divmod(rem_time, 60)
                        cv2.putText(annotated_frame, f"FOCUS TIME: {mins}:{secs:02d}", (350, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                if is_inside >= 0:
                    away_start_time = None
                    if phone_detected:
                        if phone_start_time is None: phone_start_time = time.time()
                        if time.time() - phone_start_time > 2: 
                            trigger = True
                            msg = "PHONE "
                    else:
                        phone_start_time = None
                else:
                    phone_start_time = None
                    if away_start_time is None: away_start_time = time.time()
                    if time.time() - away_start_time > 5: 
                        trigger = True
                        msg = "Come back!"

            global_alarm_trigger = trigger
            global_alarm_message = msg

            # sans 
            current_time = time.time()
            if current_time - last_tick_time >= 1.0:
                if current_mode == "STUDY":
                    if trigger: 
                        gojira_hp -= 5
                        if gojira_hp <= 0:
                            gojira_hp = 0
                            current_mode = "OBSERVE" 
                            study_end_time = None
                            global_alarm_trigger = True
                            global_alarm_message = "Damn you killed him."
                    else:
                        gojira_xp += 10
                        if gojira_hp < 100 and gojira_hp > 0:
                            gojira_hp += 1 
                        
                        xp_needed = gojira_level * 100
                        if gojira_xp >= xp_needed:
                            gojira_xp = 0
                            gojira_level += 1
                last_tick_time = current_time

            if is_inside >= 0: 
                if session_start_time is None: session_start_time = time.time() 
                sitting_time = int(time.time() - session_start_time)
                cv2.putText(annotated_frame, f"SITTING: {sitting_time} sec", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
            else: 
                if sitting_time > 0: history_xronou.append(sitting_time)
                session_start_time = None
                sitting_time = 0
                cv2.putText(annotated_frame, "AWAY", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                heatmap_matrix = np.zeros((480, 640), dtype=np.float32)

            if heatmap_enabled and np.max(heatmap_matrix) > 0:
                heatmap_norm = cv2.normalize(heatmap_matrix, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
                mask = heatmap_norm > 0
                annotated_frame[mask] = cv2.addWeighted(annotated_frame, 1.0 - heatmap_alpha, heatmap_color, heatmap_alpha, 0)[mask]

            ret, buffer = cv2.imencode('.jpg', annotated_frame) #to imencode simpiezi to kodika kai ton kani jpeg.ta apothikeui prosorina sto buffer
            frame_bytes = buffer.tobytes() #tebytes metatrepi auto to jpeg se bytes gia na taksidepsoun mesa apo to internet
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n') # to yield stelni to paketo me ta dedomena ston browser legontas tou proxi  alla den stamatai ti sinarti...

@app.route('/update_settings', methods=['POST'])
def update_settings():
    global heatmap_enabled, heatmap_alpha, dot_enabled
    data = request.get_json() 
    if 'heatmap_enabled' in data: heatmap_enabled = data['heatmap_enabled']
    if 'heatmap_alpha' in data: heatmap_alpha = float(data['heatmap_alpha'])
    if 'dot_enabled' in data: dot_enabled = data['dot_enabled']
    return jsonify({"status": "success"})

@app.route('/set_mode', methods=['POST'])
def set_mode():
    global current_mode, study_end_time, gojira_hp, gojira_xp
    data = request.get_json()
    
    mode = data.get('mode', 'OBSERVE')
    duration_minutes = data.get('duration', 0)
    
    current_mode = mode
    
    if mode == "STUDY" and duration_minutes > 0:
        study_end_time = time.time() + (duration_minutes * 60)
        if gojira_hp <= 0:
            gojira_hp = 100
            gojira_xp = 0
    else:
        study_end_time = None
        
    return jsonify({"status": "success"})

@app.route('/system_status')
def system_status():
    global global_alarm_trigger, global_alarm_message
    global current_mode, gojira_hp, gojira_xp, gojira_level
    return jsonify({
        "alarm": global_alarm_trigger, 
        "message": global_alarm_message,
        "mode": current_mode,
        "hp": gojira_hp,
        "xp": gojira_xp,
        "level": gojira_level
    })

@app.route('/')
def index():
    return '''
    <html>
        <head>
            <title> Gojira </title>
            <style>
                /* VASIKA STYLES POY ALLAZOUN ANALOGA TO THEME */
                body { text-align: center; font-family: monospace; margin: 0; transition: all 0.5s ease; }
                
                /* THEME 1: OG  */
                body.theme-classic { background-color: #121212; color: #00ff00; }
                body.theme-classic .controls { background: #1e1e1e; border: 1px solid #00ff00; }
                body.theme-classic img { border: 2px solid #00ff00; box-shadow: 0px 0px 15px #00ff00; }
                body.theme-classic hr { border-color: #333; }
                
                /* THEME 2: RED */
                body.theme-genocide { background-color: #1a0000; color: #ff3333; }
                body.theme-genocide .controls { background: #2b0000; border: 1px solid #ff0000; box-shadow: 0px 0px 10px #ff0000; }
                body.theme-genocide img { border: 2px solid #ff0000; box-shadow: 0px 0px 15px #ff0000; }
                body.theme-genocide hr { border-color: #660000; }

                /* THEME 3: BLUE */
                body.theme-pacifist { background-color: #0d1b2a; color: #e0e1dd; }
                body.theme-pacifist .controls { background: #1b263b; border: 1px solid #415a77; box-shadow: 0px 0px 10px #415a77; }
                body.theme-pacifist img { border: 2px solid #778da9; box-shadow: 0px 0px 15px #778da9; }
                body.theme-pacifist hr { border-color: #415a77; }
                
                /* KOINA STYLES GIA OLA TA THEMES */
                img { border-radius: 10px; margin: 20px 0; transition: all 0.5s ease; }
                .panel-container { display: flex; justify-content: center; flex-wrap: wrap; gap: 20px; margin-bottom: 30px; }
                .controls { padding: 20px; border-radius: 10px; text-align: left; width: 300px; box-sizing: border-box; transition: all 0.5s ease;}
                label { font-size: 16px; margin: 10px 0px; display: block; cursor: pointer; }
                input[type=range] { vertical-align: middle; width: 100%; margin-top: 10px;}
                hr { margin: 15px 0px; }
                
                #alarmBox { display: none; background-color: red; color: white; padding: 15px; font-size: 24px; font-weight: bold; border-bottom: 5px solid darkred; text-transform: uppercase;}
                
                .mode-btn { padding: 10px; margin: 5px 0; width: 100%; cursor: pointer; font-weight: bold; font-family: monospace; border: none; border-radius: 5px; text-transform: uppercase;}
                .btn-observe { background-color: #fbc02d; color: black; }
                .btn-off { background-color: #555; color: white; }
                .btn-study { background-color: #d32f2f; color: white; font-size: 16px;}
                #currentModeStatus { color: #fbc02d; font-size: 16px; text-align: center; margin-top: 15px; font-weight: bold;}
                
                .tamagotchi { border-width: 2px; text-align: center; }
                .stat-row { display: flex; justify-content: space-between; font-size: 14px; margin-bottom: 5px;}
                .bar-bg { width: 100%; background: #000; height: 12px; border-radius: 6px; overflow: hidden; margin-bottom: 10px; border: 1px solid #555;}
                .bar-fill { height: 100%; transition: width 0.3s; }
                .hp-fill { background: #ff3333; }
                .xp-fill { background: #33ccff; }
                
                .image-container { display: flex; justify-content: center; margin-bottom: 15px; background-color: #000000; padding: 10px; border-radius: 5px; border: 2px solid #333; min-height: 150px; align-items: center;}
                #gojiraImage { max-width: 100%; max-height: 150px; image-rendering: pixelated; border: none !important; box-shadow: none !important; margin: 0;}
                
                .theme-select { width: 100%; padding: 10px; background: #000; color: inherit; border: 1px solid inherit; font-family: monospace; font-size: 16px; cursor: pointer; border-radius: 5px; outline: none; }
            </select>
            </style>
        </head>
        <body class="theme-classic">
            <div id="alarmBox">SYSTEM WARNING</div>
            
            <h1 style="margin-top:20px;">--- Gojira---</h1>
            
            <img src="/video_feed" width="60%"><br>
            
            <div class="panel-container">
                <!-- PANEL 1: Sam -->
                <div class="controls tamagotchi">
                    <h3 style="margin-top: 0; text-align: center;">Sans</h3>
                    
                    <div class="image-container">
                        <img id="gojiraImage" src="/static/study.png" alt="Pet Image">
                    </div>
                    
                    <div class="stat-row">
                        <span id="levelText" style="font-weight: bold;">LEVEL: 1</span>
                        <span id="hpText" style="color: #ff3333; font-weight: bold;">HP: 100/100</span>
                    </div>
                    <div class="bar-bg"><div class="bar-fill hp-fill" id="hpBar" style="width: 100%;"></div></div>
                    
                    <div class="stat-row">
                        <span style="color: #33ccff; font-weight: bold;">EXPERIENCE</span>
                        <span id="xpText" style="color: #33ccff; font-weight: bold;">0/100</span>
                    </div>
                    <div class="bar-bg"><div class="bar-fill xp-fill" id="xpBar" style="width: 0%;"></div></div>
                </div>

                <!-- PANEL 2: MODES -->
                <div class="controls">
                    <h3 style="margin-top: 0; text-align: center;">OPERATION MODES</h3>
                    
                    <button class="mode-btn btn-observe" onclick="changeMode('OBSERVE', 0)">OBSERVING MODE</button>
                    <button class="mode-btn btn-off" onclick="changeMode('OFF', 0)">CAMERA OFF</button>
                    
                    <hr>
                    <div style="text-align: center;">
                        <label style="display: inline;">DURATION: <input type="number" id="studyMins" value="25" style="width: 50px; font-family: monospace; background: #000; color: inherit; border: 1px solid #555;"> MINS</label><br><br>
                        <button class="mode-btn btn-study" onclick="startStudy()">START STUDY SESSION</button>
                    </div>
                    
                    <div id="currentModeStatus">CURRENT MODE: OBSERVING</div>
                </div>

                <!-- PANEL 3: GRAPHICS & THEMES -->
                <div class="controls">
                    <h3 style="margin-top: 0; text-align: center;">GRAPHICS ENGINE</h3>
                    <label><input type="checkbox" id="dotToggle" checked onchange="updateSettings()"> TRACKING DOT</label>
                    <hr>
                    <label><input type="checkbox" id="heatmapToggle" checked onchange="updateSettings()"> THERMAL HEATMAP</label>
                    <label>HEATMAP OPACITY:<br><input type="range" id="heatmapAlpha" min="0.1" max="1.0" step="0.1" value="0.4" onchange="updateSettings()"></label>
                    
                    <hr>
                    <!-- NEO: To Dropdown gia ta Themes -->
                    <h3 style="margin-top: 15px; margin-bottom: 10px; text-align: center;">UI THEME</h3>
                    <select id="themeSelector" class="theme-select" onchange="applyTheme()">
                        <option value="theme-classic">CLASSIC (HACKER)</option>
                        <option value="theme-genocide">GENOCIDE (RED)</option>
                        <option value="theme-pacifist">PACIFIST (BLUE)</option>
                    </select>
                </div>
            </div>

            <script>
                // NEO: H synartisi pou allazei to Theme
                function applyTheme() {
                    const selectedTheme = document.getElementById('themeSelector').value;
                    document.body.className = selectedTheme;
                    
                    // Apothikeusi tou theme sto topiko browser (gia na to thimate an kaneis refresh)
                    localStorage.setItem('gojira_theme', selectedTheme);
                }

                // Fortosi tou theme an exeis kanei refresh
                window.onload = function() {
                    const savedTheme = localStorage.getItem('gojira_theme');
                    if(savedTheme) {
                        document.getElementById('themeSelector').value = savedTheme;
                        document.body.className = savedTheme;
                    }
                };

                function changeMode(modeType, duration) {
                    fetch('/set_mode', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({ mode: modeType, duration: duration })
                    });
                    silentUnlock(); 
                }

                function startStudy() {
                    const mins = parseFloat(document.getElementById('studyMins').value);
                    changeMode('STUDY', mins);
                }

                function updateSettings() {
                    fetch('/update_settings', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({ 
                            heatmap_enabled: document.getElementById('heatmapToggle').checked, 
                            heatmap_alpha: document.getElementById('heatmapAlpha').value,
                            dot_enabled: document.getElementById('dotToggle').checked
                        })
                    });
                    silentUnlock(); 
                }

                const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                let lastBeepTime = 0;
                let soundUnlocked = false;

                function silentUnlock() {
                    if (!soundUnlocked) {
                        if(audioCtx.state === 'suspended') { audioCtx.resume(); }
                        soundUnlocked = true;
                        document.removeEventListener('click', silentUnlock);
                    }
                }
                document.addEventListener('click', silentUnlock);

                function playBeep() {
                    if (!soundUnlocked) return; 
                    if (audioCtx.currentTime - lastBeepTime < 0.5) return; 
                    if(audioCtx.state === 'suspended') audioCtx.resume();
                    
                    const osc = audioCtx.createOscillator();
                    osc.type = 'sawtooth'; 
                    osc.frequency.setValueAtTime(800, audioCtx.currentTime);
                    osc.connect(audioCtx.destination);
                    osc.start();
                    osc.stop(audioCtx.currentTime + 0.3); 
                    lastBeepTime = audioCtx.currentTime;
                }

                setInterval(() => {
                    fetch('/system_status')
                        .then(res => res.json())
                        .then(data => {
                            const alarmBox = document.getElementById('alarmBox');
                            if (data.alarm === true) {
                                alarmBox.style.display = 'block';
                                alarmBox.innerText = "WARNING: " + data.message;
                                playBeep();
                            } else {
                                alarmBox.style.display = 'none';
                            }

                            const statusText = document.getElementById('currentModeStatus');
                            if(data.mode === 'OBSERVE') { statusText.innerHTML = "CURRENT MODE: <span style='color:#fbc02d'>OBSERVING</span>"; }
                            else if(data.mode === 'OFF') { statusText.innerHTML = "CURRENT MODE: <span style='color:#aaa'>CAMERA OFF</span>"; }
                            else if(data.mode === 'STUDY') { statusText.innerHTML = "CURRENT MODE: <span style='color:red'>STUDY ACTIVE</span>"; }

                            document.getElementById('hpText').innerText = "HP: " + data.hp + "/100";
                            document.getElementById('hpBar').style.width = data.hp + "%";
                            
                            const xpNeeded = data.level * 100;
                            document.getElementById('xpText').innerText = data.xp + "/" + xpNeeded;
                            document.getElementById('xpBar').style.width = (data.xp / xpNeeded * 100) + "%";
                            
                            document.getElementById('levelText').innerText = "LEVEL: " + data.level;

                            const imageElement = document.getElementById('gojiraImage');
                            if (data.hp <= 0) {
                                imageElement.src = "/static/dead.png";
                            } else if (data.alarm) {
                                imageElement.src = "/static/dead.png";
                            } else {
                                imageElement.src = "/static/study.png";
                            }
                        });
                }, 1000); 
            </script>
        </body>
    </html>
    '''

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    print("Live Server starting! Open browser at:") 
    print("http://192.168.1.67:5000") # Evgala tin palia IP, evala auti tou Raspberry Pi
    app.run(host='0.0.0.0', port=5000)
