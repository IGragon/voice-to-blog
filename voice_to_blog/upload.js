// Use the existing Streamlit socket. Send the next slice only after acknowledgement.
export default function ({parentElement, data, setTriggerValue}) {
  const input = parentElement.querySelector("input");
  const status = parentElement.querySelector("span");
  const file = input.files[0];
  input.onchange = () => {
    const selected = input.files[0];
    if (!selected) return;
    if (!selected.size || selected.size > data.limit ||
        !/\.(wav|mp3|m4a|webm|flac)$/i.test(selected.name)) {
      input.value = "";
      status.textContent = "Choose a supported, nonempty file up to 50 MiB.";
      return;
    }
    input.disabled = true;
    input.dataset.transfer_id = crypto.randomUUID();
    setTriggerValue("part", {transfer_id: input.dataset.transfer_id, size: selected.size});
  };
  if (data.transfer_id && !file) {
    input.disabled = true;
    status.textContent = "Remove the previous file to select another.";
    return;
  }
  if (!file || data.transfer_id !== input.dataset.transfer_id) return;
  status.textContent = data.offset === file.size ? "Upload complete" :
      "Uploading… " + Math.floor(100 * data.offset / file.size) + "%";
  if (data.offset === file.size || input.dataset.sent === String(data.offset)) return;
  input.dataset.sent = String(data.offset);
  const reader = new FileReader();
  reader.onerror = () => {
    status.textContent = "Cannot read file. Remove it and try again.";
  };
  reader.onload = () => setTriggerValue("part", {
    transfer_id: data.transfer_id, offset: data.offset, content: reader.result.split(",")[1]
  });
  reader.readAsDataURL(file.slice(data.offset, data.offset + data.chunk));
}
