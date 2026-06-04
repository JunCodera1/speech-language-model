const recordBtn = document.getElementById('record-btn');
const statusBox = document.getElementById('status');
const resultBox = document.getElementById('result-box');
const langName = document.getElementById('lang-name');
const confVal = document.getElementById('conf-val');
const transcriptText = document.getElementById('transcript-text');

let mediaRecorder;
let isRecording = false;
let fullStream = null;
let chunkTimer = null;

const languageMap = {
    'vi': 'Vietnamese 🇻🇳',
    'en': 'English 🇬🇧',
    'ja': 'Japanese 🇯🇵',
    'ko': 'Korean 🇰🇷',
    'zh': 'Chinese 🇨🇳'
};

recordBtn.addEventListener('click', async () => {
    if (!isRecording) {
        startRecording();
    } else {
        stopRecording();
    }
});

async function startRecording() {
    try {
        fullStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        isRecording = true;
        recordBtn.classList.add('recording');
        statusBox.textContent = "🎤 Listening... (Click to stop)";
        statusBox.classList.add('active');

        // Xóa transcript cũ, hiện khung kết quả ngay
        transcriptText.innerHTML = '<span class="cursor-blink">|</span>';
        langName.textContent = '...';
        confVal.textContent = '...';
        resultBox.classList.remove('hidden');
        setTimeout(() => resultBox.classList.add('show'), 50);

        // Bắt đầu vòng lặp ghi-gửi liên tục
        recordAndSendChunk();
    } catch (err) {
        alert("Please allow microphone access to use VoiceAI.");
        console.error(err);
    }
}

function recordAndSendChunk() {
    if (!isRecording || !fullStream) return;

    let chunks = [];
    const rec = new MediaRecorder(fullStream);

    rec.ondataavailable = e => {
        if (e.data.size > 0) chunks.push(e.data);
    };

    rec.onstop = async () => {
        if (!isRecording) return; // Người dùng đã bấm dừng
        const blob = new Blob(chunks, { type: 'audio/webm' });
        if (blob.size > 2000) {
            await sendChunkToBackend(blob);
        }
        // Tiếp tục vòng lặp tiếp theo
        if (isRecording) {
            recordAndSendChunk();
        }
    };

    rec.start();
    // Thu âm 5 giây cho mỗi chunk (đủ dài để LID chính xác)
    chunkTimer = setTimeout(() => {
        if (rec.state !== 'inactive') {
            rec.stop();
        }
    }, 5000);
}

async function sendChunkToBackend(audioBlob) {
    const formData = new FormData();
    formData.append('audio', audioBlob, 'record.webm');

    try {
        statusBox.textContent = "🔄 Analyzing...";

        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        if (response.ok) {
            const data = await response.json();

            // Cập nhật ngôn ngữ
            langName.textContent = languageMap[data.language] || data.language.toUpperCase();
            confVal.textContent = (data.confidence * 100).toFixed(2) + "%";

            // Nối văn bản mới vào Live Transcript
            const newText = data.transcript || "";
            if (newText.length > 0) {
                const cursorEl = transcriptText.querySelector('.cursor-blink');
                if (cursorEl) cursorEl.remove();

                const span = document.createElement('span');
                span.className = 'new-text-chunk';
                span.textContent = newText + ' ';
                transcriptText.appendChild(span);

                const cursor = document.createElement('span');
                cursor.className = 'cursor-blink';
                cursor.textContent = '|';
                transcriptText.appendChild(cursor);

                transcriptText.scrollTop = transcriptText.scrollHeight;
            }

            if (isRecording) {
                statusBox.textContent = "🎤 Listening... (Click to stop)";
            }
        }
    } catch (err) {
        console.error("Streaming error:", err);
        statusBox.textContent = "⚠️ Server connection failed. Make sure you access via http://localhost:8000";
    }
}

function stopRecording() {
    isRecording = false;

    if (chunkTimer) {
        clearTimeout(chunkTimer);
        chunkTimer = null;
    }
    if (fullStream) {
        fullStream.getTracks().forEach(t => t.stop());
        fullStream = null;
    }

    recordBtn.classList.remove('recording');
    statusBox.textContent = "✅ Done! Click mic to record again.";
    statusBox.classList.remove('active');

    const cursorEl = transcriptText.querySelector('.cursor-blink');
    if (cursorEl) cursorEl.remove();
}

// ==========================================
// FILE UPLOAD (Drag & Drop + Click Browse)
// ==========================================
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const fileNameBox = document.getElementById('file-name');

// Click vào vùng upload → mở hộp thoại chọn file
dropZone.addEventListener('click', () => fileInput.click());

// Khi chọn file xong
fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileUpload(e.target.files[0]);
    }
});

// Drag & Drop events
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
        handleFileUpload(e.dataTransfer.files[0]);
    }
});

async function handleFileUpload(file) {
    // Hiện tên file
    fileNameBox.textContent = '📁 ' + file.name + ' (' + (file.size / 1024).toFixed(1) + ' KB)';
    fileNameBox.classList.remove('hidden');

    // Hiện progress bar
    const progressContainer = document.getElementById('progress-container');
    const progressFill = document.getElementById('progress-fill');
    const progressTextEl = document.getElementById('progress-text');
    progressContainer.classList.remove('hidden');
    progressFill.style.width = '0%';
    progressTextEl.textContent = '0%';

    statusBox.textContent = "🔄 Processing...";
    transcriptText.innerHTML = '';
    langName.textContent = '...';
    confVal.textContent = '...';
    resultBox.classList.remove('hidden');
    setTimeout(() => resultBox.classList.add('show'), 50);

    // Gửi file qua endpoint Streaming (SSE)
    const formData = new FormData();
    formData.append('audio', file, file.name);

    try {
        const response = await fetch('/predict-stream', {
            method: 'POST',
            body: formData
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop(); // Giữ lại dòng chưa hoàn chỉnh

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                const data = JSON.parse(line.slice(6));

                if (data.message) {
                    statusBox.textContent = data.message;
                }

                if (data.step === 'lid_done') {
                    langName.textContent = languageMap[data.language] || data.language.toUpperCase();
                    confVal.textContent = (data.confidence * 100).toFixed(2) + "%";
                    progressFill.style.width = '5%';
                    progressTextEl.textContent = 'LID ✓ | Audio: ' + data.duration + 's';
                }

                if (data.step === 'transcribing' || data.step === 'chunk_done') {
                    progressFill.style.width = Math.max(5, data.progress) + '%';
                    progressTextEl.textContent = data.progress + '%';
                    if (data.language) {
                        langName.textContent = languageMap[data.language] || data.language.toUpperCase();
                        confVal.textContent = (data.confidence * 100).toFixed(2) + "%";
                    }
                }

                if (data.step === 'chunk_done' && data.text) {
                    // Hiện nhãn ngôn ngữ cho từng đoạn
                    const langBadge = document.createElement('span');
                    langBadge.style.cssText = 'font-size:0.65rem;background:rgba(99,102,241,0.3);padding:1px 5px;border-radius:4px;margin-right:4px;font-style:normal;color:#a5b4fc;';
                    langBadge.textContent = (data.language || '??').toUpperCase();
                    transcriptText.appendChild(langBadge);

                    const span = document.createElement('span');
                    span.className = 'new-text-chunk';
                    span.textContent = data.text + ' ';
                    transcriptText.appendChild(span);
                    transcriptText.scrollTop = transcriptText.scrollHeight;
                }

                if (data.step === 'done') {
                    progressFill.style.width = '100%';
                    progressTextEl.textContent = '100% ✅';
                    statusBox.textContent = "✅ Analysis complete!";
                }

                if (data.step === 'error') {
                    statusBox.textContent = "⚠️ Error: " + data.message;
                }
            }
        }
    } catch (err) {
        statusBox.textContent = "⚠️ Failed. Make sure server is running at http://localhost:8000";
        console.error(err);
    }
}
