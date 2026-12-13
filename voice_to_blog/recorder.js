// Keep the original clip in this tab while Streamlit receives it over its WebSocket.
export default function ({parentElement, setTriggerValue}) {
  const button = parentElement.querySelector("button");
  const status = parentElement.querySelector("span");
  const audio = parentElement.querySelector("audio");
  const save = parentElement.querySelector("a");
  let recorder, timer, url, disposed = false;

  function release() {
    clearInterval(timer);
    recorder?.stream.getTracks().forEach(track => track.stop());
    button.textContent = "Record";
    button.disabled = false;
  }

  button.onclick = async () => {
    if (recorder?.state === "recording") {
      button.disabled = true;
      recorder.stop();
      return;
    }
    button.disabled = true;
    status.textContent = "Waiting for microphone…";
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio: true});
      if (disposed) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      recorder = new MediaRecorder(stream, {audioBitsPerSecond: 64000});
      const chunks = [];
      recorder.ondataavailable = event => chunks.push(event.data);
      recorder.onstop = () => {
        release();
        if (disposed) return;
        const clip = new Blob(chunks, {type: recorder.mimeType});
        if (!clip.size) {
          status.textContent = "Empty recording. Check the microphone and retry.";
          return;
        }
        button.hidden = true;
        url = URL.createObjectURL(clip);
        audio.src = save.href = url;
        save.download = clip.type.includes("mp4") ? "note.m4a" : "note.webm";
        audio.hidden = save.hidden = false;
        status.textContent = "Save a copy before leaving this page.";
        const reader = new FileReader();
        reader.onload = () => setTriggerValue("clip", reader.result.split(",")[1]);
        reader.readAsDataURL(clip);
      };
      recorder.start(1000);
      const start = Date.now();
      status.textContent = "Recording…";
      button.textContent = "Stop recording";
      button.disabled = false;
      timer = setInterval(() => {
        const seconds = Math.floor((Date.now() - start) / 1000);
        status.textContent = Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2,"0");
        if (seconds >= 899 && recorder.state === "recording") recorder.stop();
      }, 500);
    } catch (error) {
      stream?.getTracks().forEach(track => track.stop());
      release();
      status.textContent = error.name + ": " + error.message;
    }
  };
  return () => {
    disposed = true;
    release();
    if (url) URL.revokeObjectURL(url);
  };
}
