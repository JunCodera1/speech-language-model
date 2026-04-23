const recordBtn = document.getElementById('record-btn');
const statusBox = document.getElementById('status');
const resultBox = document.getElementById('result-box');
const langName = document.getElementById('lang-name');
const confVal = document.getElementById('conf-val');
const transcriptText = document.getElementById('transcript-text');

let mediaRecorder;
let audioChunks = [];
let isRecording = false;

const languageMap = {
    'vi': 'Vietnamese 🇻🇳',
    'en': 'English 🇬🇧',
    'ja': 'Japanese 🇯🇵',
    'ko': 'Korean 🇰🇷',
    'zh': 'Chinese 🇨🇳'
};

// Event listener for Start/Stop
recordBtn.addEventListener('click', async () => {
    if (!isRecording) {
        startRecording();
    } else {
        stopRecording();
    }
});

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        audioChunks = [];

        mediaRecorder.ondataavailable = e => {
            if (e.data.size > 0) audioChunks.push(e.data);
        };

        mediaRecorder.onstop = sendDataToBackend;

        mediaRecorder.start();
        isRecording = true;
        recordBtn.classList.add('recording');
        statusBox.textContent = "Listening... (Click to stop)";
        statusBox.classList.add('active');
        resultBox.classList.remove('show');
    } catch (err) {
        alert("Please allow microphone access to use VoiceAI.");
        console.error(err);
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
        mediaRecorder.stop();
        mediaRecorder.stream.getTracks().forEach(t => t.stop());
    }
    isRecording = false;
    recordBtn.classList.remove('recording');
    statusBox.textContent = "Analyzing audio signal...";
    statusBox.classList.remove('active');
}

async function sendDataToBackend() {
    const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
    const formData = new FormData();
    formData.append('audio', audioBlob, 'record.webm');

    try {
        // Send to FastAPI Endpoint
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        if (response.ok) {
            const data = await response.json();
            langName.textContent = languageMap[data.language] || data.language.toUpperCase();
            confVal.textContent = (data.confidence * 100).toFixed(2) + "%";
            transcriptText.textContent = '"' + (data.transcript || "Không rõ") + '"';

            resultBox.classList.remove('hidden');
            setTimeout(() => resultBox.classList.add('show'), 50);
            statusBox.textContent = "Ready to listen...";
        } else {
            throw new Error("Server Inference Error");
        }
    } catch (err) {
        statusBox.textContent = "Failed to analyze audio.";
        console.error(err);
    }
}
