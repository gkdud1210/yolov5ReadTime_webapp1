/**
 * YOLOv5 실시간 객체 탐지 웹앱
 * TensorFlow.js + COCO-SSD 기반
 */

// ─────────────────────────────────────────────
//  전역 상태
// ─────────────────────────────────────────────
const STATE = {
  model: null,
  stream: null,
  isRunning: false,
  animFrameId: null,
  frameCount: 0,
  frameSkip: 1,
  detectionCount: 0,
  classStats: {},       // { label: count }
  currentDetections: [],
  captures: [],
  fpsData: { last: 0, frames: 0, fps: 0 },
};

// ─────────────────────────────────────────────
//  DOM 참조
// ─────────────────────────────────────────────
const $ = id => document.getElementById(id);
const video          = $('webcam-video');
const canvas         = $('detection-canvas');
const ctx            = canvas.getContext('2d');
const videoOverlay   = $('video-overlay');
const loadingOverlay = $('loading-overlay');
const loadingText    = $('loading-text');
const statusBadge    = $('status-badge');
const fpsBadge       = $('fps-badge');
const liveDot        = $('live-dot');

const btnStart       = $('btn-start');
const btnStop        = $('btn-stop');
const btnCapture     = $('btn-capture');
const btnResetStats  = $('btn-reset-stats');
const btnClearGallery = $('btn-clear-gallery');

const modelSelect    = $('model-select');
const confidenceSlider = $('confidence-slider');
const confidenceValue  = $('confidence-value');
const frameSkipSlider  = $('frame-skip-slider');
const frameSkipValue   = $('frame-skip-value');
const bboxToggle     = $('bbox-toggle');
const labelToggle    = $('label-toggle');

const statTotal    = $('stat-total');
const statCurrent  = $('stat-current');
const statClasses  = $('stat-classes');
const statFrames   = $('stat-frames');

const detectionList = $('detection-list');
const classStatsEl  = $('class-stats');
const captureGallery = $('capture-gallery');

const imageModal   = $('image-modal');
const modalImage   = $('modal-image');
const modalDownload = $('modal-download');
const modalInfo    = $('modal-info');
const modalClose   = $('modal-close');
const modalBackdrop = $('modal-backdrop');

// ─────────────────────────────────────────────
//  클래스별 색상 팔레트 (80 COCO classes)
// ─────────────────────────────────────────────
const COLOR_PALETTE = [
  '#4f8ef7','#f43f5e','#22c55e','#f59e0b','#a78bfa',
  '#06b6d4','#fb923c','#84cc16','#e879f9','#38bdf8',
  '#34d399','#fbbf24','#818cf8','#f472b6','#2dd4bf',
  '#60a5fa','#4ade80','#facc15','#c084fc','#fb7185',
];

const classColorMap = {};

function getClassColor(label) {
  if (!classColorMap[label]) {
    const keys = Object.keys(classColorMap);
    classColorMap[label] = COLOR_PALETTE[keys.length % COLOR_PALETTE.length];
  }
  return classColorMap[label];
}

// ─────────────────────────────────────────────
//  설정 슬라이더 연동
// ─────────────────────────────────────────────
confidenceSlider.addEventListener('input', () => {
  const v = parseFloat(confidenceSlider.value);
  confidenceValue.textContent = Math.round(v * 100) + '%';
});

frameSkipSlider.addEventListener('input', () => {
  const v = parseInt(frameSkipSlider.value);
  STATE.frameSkip = v;
  frameSkipValue.textContent = v === 1 ? '1 (모든 프레임)' : `${v} (매 ${v}번째)`;
});

// ─────────────────────────────────────────────
//  모델 로드
// ─────────────────────────────────────────────
async function loadModel() {
  showLoading('모델 로딩 중...');
  try {
    const base = modelSelect.value;
    STATE.model = await cocoSsd.load({ base });
    hideLoading();
    showToast('모델 로드 완료!', 'success', 'fa-check-circle');
    return true;
  } catch (err) {
    hideLoading();
    showToast('모델 로드 실패: ' + err.message, 'error', 'fa-exclamation-circle');
    console.error(err);
    return false;
  }
}

// ─────────────────────────────────────────────
//  웹캠 시작
// ─────────────────────────────────────────────
async function startWebcam() {
  try {
    STATE.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false,
    });
    video.srcObject = STATE.stream;
    return new Promise(resolve => {
      video.onloadedmetadata = () => {
        video.play();
        resolve(true);
      };
    });
  } catch (err) {
    showToast('카메라 접근 실패: ' + err.message, 'error', 'fa-video-slash');
    return false;
  }
}

// ─────────────────────────────────────────────
//  탐지 루프
// ─────────────────────────────────────────────
function detectionLoop(timestamp) {
  if (!STATE.isRunning) return;

  // FPS 계산
  STATE.fpsData.frames++;
  if (timestamp - STATE.fpsData.last >= 1000) {
    STATE.fpsData.fps = STATE.fpsData.frames;
    STATE.fpsData.frames = 0;
    STATE.fpsData.last = timestamp;
    fpsBadge.textContent = `${STATE.fpsData.fps} FPS`;
  }

  STATE.frameCount++;
  if (STATE.frameCount % STATE.frameSkip === 0) {
    runDetection();
  }

  STATE.animFrameId = requestAnimationFrame(detectionLoop);
}

async function runDetection() {
  if (!STATE.model || video.readyState < 2) return;

  const threshold = parseFloat(confidenceSlider.value);

  try {
    const predictions = await STATE.model.detect(video, 20, threshold);
    const W = canvas.width;
    const H = canvas.height;

    // 캔버스 초기화
    ctx.clearRect(0, 0, W, H);

    STATE.currentDetections = predictions;
    STATE.detectionCount += predictions.length;
    statFrames.textContent = formatNum(STATE.frameCount);
    statTotal.textContent  = formatNum(STATE.detectionCount);
    statCurrent.textContent = predictions.length;

    // 클래스 통계 업데이트
    predictions.forEach(p => {
      const lbl = p.class;
      STATE.classStats[lbl] = (STATE.classStats[lbl] || 0) + 1;
      getClassColor(lbl); // 색상 등록
    });
    statClasses.textContent = Object.keys(STATE.classStats).length;

    // 바운딩 박스 & 라벨 그리기
    const showBBox  = bboxToggle.checked;
    const showLabel = labelToggle.checked;
    const scaleX = W / video.videoWidth;
    const scaleY = H / video.videoHeight;

    predictions.forEach(pred => {
      const [bx, by, bw, bh] = pred.bbox;
      const color = getClassColor(pred.class);
      const conf  = (pred.score * 100).toFixed(1);
      const x = bx * scaleX;
      const y = by * scaleY;
      const w = bw * scaleX;
      const h = bh * scaleY;

      if (showBBox) {
        // 박스 그림자 효과
        ctx.shadowColor = color;
        ctx.shadowBlur  = 8;
        ctx.strokeStyle = color;
        ctx.lineWidth   = 2.5;
        ctx.strokeRect(x, y, w, h);
        ctx.shadowBlur  = 0;

        // 박스 배경 (반투명)
        ctx.fillStyle = hexToRgba(color, 0.08);
        ctx.fillRect(x, y, w, h);
      }

      if (showLabel) {
        const labelText = `${pred.class} ${conf}%`;
        ctx.font = 'bold 13px Inter, sans-serif';
        const textW = ctx.measureText(labelText).width;
        const textH = 22;
        const lx = x;
        const ly = y - textH < 0 ? y : y - textH;

        // 라벨 배경
        ctx.fillStyle = color;
        ctx.fillRect(lx, ly, textW + 12, textH);

        // 라벨 텍스트
        ctx.fillStyle = '#ffffff';
        ctx.fillText(labelText, lx + 6, ly + 15);
      }
    });

    // 탐지 리스트 업데이트
    updateDetectionList(predictions);
    updateClassStats();
  } catch (err) {
    console.warn('탐지 오류:', err);
  }
}

// ─────────────────────────────────────────────
//  캔버스 크기 동기화
// ─────────────────────────────────────────────
function syncCanvasSize() {
  if (video.videoWidth && video.videoHeight) {
    canvas.width  = video.videoWidth;
    canvas.height = video.videoHeight;
  } else {
    const rect = video.getBoundingClientRect();
    canvas.width  = rect.width  || 1280;
    canvas.height = rect.height || 720;
  }
}

// ─────────────────────────────────────────────
//  탐지 리스트 렌더링
// ─────────────────────────────────────────────
function updateDetectionList(predictions) {
  if (predictions.length === 0) {
    detectionList.innerHTML = '<li class="empty-msg">탐지된 객체가 없습니다</li>';
    return;
  }
  detectionList.innerHTML = predictions.map(p => {
    const color = getClassColor(p.class);
    const conf  = (p.score * 100).toFixed(1);
    return `
      <li class="detection-item">
        <span class="obj-name">
          <span class="obj-color-dot" style="background:${color}"></span>
          ${capitalizeFirst(p.class)}
        </span>
        <span class="obj-confidence">${conf}%</span>
      </li>`;
  }).join('');
}

// ─────────────────────────────────────────────
//  클래스 통계 렌더링
// ─────────────────────────────────────────────
function updateClassStats() {
  const entries = Object.entries(STATE.classStats).sort((a, b) => b[1] - a[1]);
  if (entries.length === 0) {
    classStatsEl.innerHTML = '<p class="empty-msg">아직 탐지 기록이 없습니다</p>';
    return;
  }
  const maxCount = entries[0][1];
  classStatsEl.innerHTML = entries.map(([label, count]) => {
    const color = getClassColor(label);
    const pct   = (count / maxCount) * 100;
    return `
      <div class="class-stat-item">
        <span class="class-name">${capitalizeFirst(label)}</span>
        <div class="class-bar-bg">
          <div class="class-bar-fill" style="width:${pct}%;background:${color}"></div>
        </div>
        <span class="class-count">${count}</span>
      </div>`;
  }).join('');
}

// ─────────────────────────────────────────────
//  시작 버튼
// ─────────────────────────────────────────────
btnStart.addEventListener('click', async () => {
  btnStart.disabled = true;

  // 모델이 없으면 로드
  if (!STATE.model) {
    const ok = await loadModel();
    if (!ok) { btnStart.disabled = false; return; }
  }

  // 웹캠 시작
  showLoading('카메라 연결 중...');
  const camOk = await startWebcam();
  hideLoading();
  if (!camOk) { btnStart.disabled = false; return; }

  // 캔버스 크기 설정
  video.addEventListener('loadeddata', syncCanvasSize, { once: true });
  syncCanvasSize();

  // 오버레이 숨기기
  videoOverlay.style.display = 'none';

  // 상태 업데이트
  STATE.isRunning = true;
  STATE.frameCount = 0;
  STATE.fpsData = { last: 0, frames: 0, fps: 0 };

  setStatus('live');
  btnStop.disabled    = false;
  btnCapture.disabled = false;
  btnStart.disabled   = true;

  // 루프 시작
  STATE.animFrameId = requestAnimationFrame(detectionLoop);
  showToast('실시간 탐지 시작!', 'success', 'fa-play');
});

// ─────────────────────────────────────────────
//  중지 버튼
// ─────────────────────────────────────────────
btnStop.addEventListener('click', () => {
  stopDetection();
  showToast('탐지가 중지되었습니다', 'info', 'fa-stop');
});

function stopDetection() {
  STATE.isRunning = false;

  if (STATE.animFrameId) {
    cancelAnimationFrame(STATE.animFrameId);
    STATE.animFrameId = null;
  }
  if (STATE.stream) {
    STATE.stream.getTracks().forEach(t => t.stop());
    STATE.stream = null;
  }

  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  videoOverlay.style.display = 'flex';
  setStatus('idle');
  fpsBadge.textContent = '0 FPS';
  btnStart.disabled   = false;
  btnStop.disabled    = true;
  btnCapture.disabled = true;
  updateDetectionList([]);
}

// ─────────────────────────────────────────────
//  캡처 버튼
// ─────────────────────────────────────────────
btnCapture.addEventListener('click', () => {
  captureFrame();
});

function captureFrame() {
  if (!STATE.isRunning || video.readyState < 2) return;

  // 합성 캔버스
  const tmpCanvas = document.createElement('canvas');
  tmpCanvas.width  = video.videoWidth  || 1280;
  tmpCanvas.height = video.videoHeight || 720;
  const tmpCtx = tmpCanvas.getContext('2d');

  // 비디오 + 탐지 결과 합성 (거울 효과 유지)
  tmpCtx.save();
  tmpCtx.translate(tmpCanvas.width, 0);
  tmpCtx.scale(-1, 1);
  tmpCtx.drawImage(video, 0, 0, tmpCanvas.width, tmpCanvas.height);
  tmpCtx.restore();

  // 바운딩박스 & 라벨 오버레이 복사
  tmpCtx.save();
  tmpCtx.translate(tmpCanvas.width, 0);
  tmpCtx.scale(-1, 1);
  tmpCtx.drawImage(canvas, 0, 0, tmpCanvas.width, tmpCanvas.height);
  tmpCtx.restore();

  const dataURL = tmpCanvas.toDataURL('image/png');
  const now = new Date();
  const timeStr = now.toLocaleTimeString('ko-KR');
  const objCount = STATE.currentDetections.length;

  STATE.captures.unshift({ dataURL, timeStr, objCount });
  renderGallery();

  showToast(`캡처 완료! 객체 ${objCount}개 탐지됨`, 'success', 'fa-camera');
}

// ─────────────────────────────────────────────
//  갤러리 렌더링
// ─────────────────────────────────────────────
function renderGallery() {
  if (STATE.captures.length === 0) {
    captureGallery.innerHTML = '<p class="empty-msg">캡처된 이미지가 없습니다</p>';
    return;
  }
  captureGallery.innerHTML = STATE.captures.map((cap, i) => `
    <div class="gallery-item" data-index="${i}">
      <img src="${cap.dataURL}" alt="캡처 ${i + 1}" />
      <div class="gallery-label">${cap.timeStr} · ${cap.objCount}개</div>
    </div>`
  ).join('');

  captureGallery.querySelectorAll('.gallery-item').forEach(item => {
    item.addEventListener('click', () => {
      const idx = parseInt(item.dataset.index);
      openModal(STATE.captures[idx]);
    });
  });
}

// ─────────────────────────────────────────────
//  갤러리 비우기
// ─────────────────────────────────────────────
btnClearGallery.addEventListener('click', () => {
  STATE.captures = [];
  renderGallery();
  showToast('갤러리가 초기화되었습니다', 'info', 'fa-trash');
});

// ─────────────────────────────────────────────
//  모달
// ─────────────────────────────────────────────
function openModal(cap) {
  modalImage.src = cap.dataURL;
  modalDownload.href = cap.dataURL;
  modalInfo.textContent = `${cap.timeStr} · 객체 ${cap.objCount}개`;
  imageModal.style.display = 'flex';
}

modalClose.addEventListener('click', closeModal);
modalBackdrop.addEventListener('click', closeModal);

function closeModal() {
  imageModal.style.display = 'none';
  modalImage.src = '';
}

// ─────────────────────────────────────────────
//  통계 초기화
// ─────────────────────────────────────────────
btnResetStats.addEventListener('click', () => {
  STATE.detectionCount = 0;
  STATE.classStats = {};
  STATE.frameCount = 0;
  STATE.fpsData = { last: 0, frames: 0, fps: 0 };

  statTotal.textContent   = '0';
  statCurrent.textContent = '0';
  statClasses.textContent = '0';
  statFrames.textContent  = '0';
  fpsBadge.textContent    = '0 FPS';

  updateDetectionList([]);
  updateClassStats();
  showToast('통계가 초기화되었습니다', 'info', 'fa-redo');
});

// ─────────────────────────────────────────────
//  상태 표시
// ─────────────────────────────────────────────
function setStatus(mode) {
  statusBadge.className = 'badge badge-live';
  liveDot.className = 'pulse-dot';

  if (mode === 'live') {
    statusBadge.innerHTML = '<span class="badge-dot"></span> 탐지 중';
    statusBadge.classList.add('active');
    liveDot.classList.add('active');
  } else if (mode === 'idle') {
    statusBadge.innerHTML = '<span class="badge-dot"></span> 대기 중';
  } else if (mode === 'error') {
    statusBadge.innerHTML = '<span class="badge-dot"></span> 오류';
    statusBadge.classList.add('danger');
  }
}

// ─────────────────────────────────────────────
//  로딩 오버레이
// ─────────────────────────────────────────────
function showLoading(text = '처리 중...') {
  loadingText.textContent = text;
  loadingOverlay.style.display = 'flex';
}

function hideLoading() {
  loadingOverlay.style.display = 'none';
}

// ─────────────────────────────────────────────
//  토스트 알림
// ─────────────────────────────────────────────
function showToast(message, type = 'info', icon = 'fa-info-circle') {
  const container = $('toast-container');
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.innerHTML = `<i class="fas ${icon}"></i> ${message}`;
  container.appendChild(toast);

  setTimeout(() => {
    toast.style.animation = 'toast-out 0.3s ease forwards';
    setTimeout(() => toast.remove(), 300);
  }, 3000);
}

// ─────────────────────────────────────────────
//  유틸
// ─────────────────────────────────────────────
function capitalizeFirst(str) {
  return str.charAt(0).toUpperCase() + str.slice(1);
}

function formatNum(n) {
  return n.toLocaleString('ko-KR');
}

function hexToRgba(hex, alpha) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

// ─────────────────────────────────────────────
//  페이지 언로드 시 정리
// ─────────────────────────────────────────────
window.addEventListener('beforeunload', () => {
  stopDetection();
});

// ─────────────────────────────────────────────
//  창 크기 변경 시 캔버스 재동기화
// ─────────────────────────────────────────────
window.addEventListener('resize', () => {
  if (STATE.isRunning) syncCanvasSize();
});

// ─────────────────────────────────────────────
//  초기화
// ─────────────────────────────────────────────
console.log('🚀 YOLOv5 실시간 객체 탐지 웹앱 로드 완료');
