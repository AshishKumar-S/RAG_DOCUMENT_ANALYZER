const fileInput = document.getElementById("pdfFile");
const fileNameEl = document.getElementById("fileName");
const processBtn = document.getElementById("processBtn");
const uploadStatus = document.getElementById("uploadStatus");
const chatBox = document.getElementById("chatBox");
const userQueryEl = document.getElementById("userQuery");
const sendBtn = document.getElementById("sendBtn");

let knowledgeBaseReady = false;

fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) {
    fileNameEl.textContent = fileInput.files[0].name;
  } else {
    fileNameEl.textContent = "No file selected";
  }
});

function setUploadStatus(text, kind) {
  uploadStatus.textContent = text;
  uploadStatus.className = "status-msg" + (kind ? " " + kind : "");
}

async function uploadDoc() {
  if (!fileInput.files.length) {
    setUploadStatus("Please choose a PDF file first.", "error");
    return;
  }

  const file = fileInput.files[0];
  const formData = new FormData();
  formData.append("file", file);

  processBtn.disabled = true;
  setUploadStatus("Training AI on your document\u2026", "loading");

  try {
    const response = await fetch("/upload", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      throw new Error("Upload failed with status " + response.status);
    }

    const data = await response.json();

    if (data.status === "Success") {
      knowledgeBaseReady = true;
      setUploadStatus("\u2705 " + data.message, "success");
      userQueryEl.disabled = false;
      sendBtn.disabled = false;
    } else {
      setUploadStatus(data.message || "Something went wrong during processing.", "error");
    }
  } catch (err) {
    console.error(err);
    setUploadStatus("Upload failed. Please check the server and try again.", "error");
  } finally {
    processBtn.disabled = false;
  }
}

function handleEnter(event) {
  if (event.key === "Enter") {
    sendQuery();
  }
}

function appendMessage({ role, text, isError, sources }) {
  const wrapper = document.createElement("div");
  wrapper.className = "message " + (role === "user" ? "user-message" : "ai-message");

  const avatar = document.createElement("div");
  avatar.className = "avatar " + (role === "user" ? "user-avatar" : "ai-avatar");
  avatar.textContent = role === "user" ? "U" : "AI";

  const content = document.createElement("div");
  content.className = "message-content" + (isError ? " error-text" : "");
  content.textContent = text;

  wrapper.appendChild(avatar);
  wrapper.appendChild(content);

  if (sources && sources.length > 0) {
    const details = document.createElement("details");
    details.className = "message-sources";

    const summary = document.createElement("summary");
    summary.textContent = "View sources (" + sources.length + ")";
    details.appendChild(summary);

    const list = document.createElement("ul");
    sources.forEach((s) => {
      const li = document.createElement("li");
      const pageLabel = s.page ? "Page " + s.page + ": " : "";
      li.textContent = pageLabel + s.snippet;
      list.appendChild(li);
    });
    details.appendChild(list);

    content.appendChild(details);
  }

  chatBox.appendChild(wrapper);
  chatBox.scrollTop = chatBox.scrollHeight;
}

async function sendQuery() {
  const question = userQueryEl.value.trim();
  if (!question) return;

  if (!knowledgeBaseReady) {
    appendMessage({
      role: "ai",
      text: "Please upload and train a PDF before asking questions.",
      isError: true,
    });
    return;
  }

  appendMessage({ role: "user", text: question });
  userQueryEl.value = "";
  userQueryEl.disabled = true;
  sendBtn.disabled = true;

  const thinkingId = "thinking-" + Date.now();
  const thinkingEl = document.createElement("div");
  thinkingEl.className = "message ai-message";
  thinkingEl.id = thinkingId;
  thinkingEl.innerHTML =
    '<div class="avatar ai-avatar">AI</div><div class="message-content">Thinking\u2026</div>';
  chatBox.appendChild(thinkingEl);
  chatBox.scrollTop = chatBox.scrollHeight;

  try {
    const formData = new FormData();
    formData.append("query", question);

    const response = await fetch("/ask", {
      method: "POST",
      body: formData,
    });

    document.getElementById(thinkingId)?.remove();

    if (!response.ok) {
      throw new Error("Request failed with status " + response.status);
    }

    const data = await response.json();
    appendMessage({
      role: "ai",
      text: data.answer || "No answer returned.",
      sources: data.sources,
    });
  } catch (err) {
    console.error(err);
    document.getElementById(thinkingId)?.remove();
    appendMessage({
      role: "ai",
      text: "Sorry, I encountered an error. Please check that a PDF has been uploaded and try again.",
      isError: true,
    });
  } finally {
    userQueryEl.disabled = false;
    sendBtn.disabled = false;
    userQueryEl.focus();
  }
}