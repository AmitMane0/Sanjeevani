const button = document.getElementById('record-button');
const status = document.getElementById('status');

let mediaRecorder = null;
let stream = null;
let chunks = [];
let isRecording = false;

function updateUi(label, text, recordingState) {
  button.textContent = label;
  button.classList.toggle('recording', recordingState);
  status.textContent = text;
  status.classList.toggle('error', false);
}

function notifyParent(payload) {
  window.parent.postMessage({
    type: 'streamlit:componentSendData',
    data: payload,
  }, '*');
}

function setReady() {
  window.parent.postMessage({ type: 'streamlit:componentReady' }, '*');
}

function setFrameHeight(height) {
  window.parent.postMessage({ type: 'streamlit:setFrameHeight', height }, '*');
}

async function toggleRecording() {
  if (isRecording) {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
      mediaRecorder.stop();
    }
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
    }
    updateUi('🎤 Start Recording', 'Processing audio...', false);
    return;
  }

  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Microphone access is not supported in this browser.');
    }

    const permissionStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    stream = permissionStream;
    chunks = [];
    mediaRecorder = new MediaRecorder(stream);

    mediaRecorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        chunks.push(event.data);
      }
    };

    mediaRecorder.onstop = () => {
      const blob = new Blob(chunks, { type: mediaRecorder.mimeType || 'audio/webm' });
      const reader = new FileReader();
      reader.onloadend = () => {
        const base64 = reader.result.split(',')[1];
        notifyParent({
          audio_data: base64,
          mime_type: blob.type || 'audio/webm',
          bytes: blob.size,
        });
        updateUi('🎤 Record Again', 'Recording complete. Click the transcribe button to continue.', false);
      };
      reader.readAsDataURL(blob);

      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
      stream = null;
      mediaRecorder = null;
      isRecording = false;
      chunks = [];
    };

    mediaRecorder.start();
    isRecording = true;
    updateUi('⏹ Stop Recording', 'Recording in progress... Speak now.', true);
  } catch (error) {
    console.error(error);
    const message = error.message || 'Unable to access microphone. Please allow microphone permission in your browser.';
    notifyParent({ error: message });
    updateUi('🎤 Start Recording', message, false);
    status.classList.toggle('error', true);
  }
}

button.addEventListener('click', toggleRecording);
setReady();
setFrameHeight(140);
