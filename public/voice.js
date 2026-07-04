// Voice input for the POC — browser Web Speech API (no backend STT needed).
//
// We don't run a transcription model server-side; we transcribe in the browser
// with SpeechRecognition and write the result into Chainlit's composer (the user
// reviews it and hits send). Loaded via [UI] custom_js in .chainlit/config.toml.
(function () {
  "use strict";

  var SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  var listening = false;
  var recognition = null;

  // Chainlit's composer is a React-controlled <textarea>. To set its value so
  // React notices, we use the native setter and dispatch a real 'input' event.
  function setComposerText(text) {
    var ta = document.querySelector("#chat-input");
    if (!ta) return;
    var setter = Object.getOwnPropertyDescriptor(
      window.HTMLTextAreaElement.prototype,
      "value"
    ).set;
    setter.call(ta, text);
    ta.dispatchEvent(new Event("input", { bubbles: true }));
    ta.focus();
  }

  function setButtonState(btn, active) {
    btn.style.background = active ? "#e11d48" : "transparent";
    btn.style.color = active ? "#fff" : "inherit";
    btn.title = active ? "Listening… click to stop" : "Speak (voice input)";
  }

  function startListening(btn) {
    if (!SR) {
      alert("Your browser does not support speech recognition (try Chrome).");
      return;
    }
    if (listening) {
      recognition && recognition.stop();
      return;
    }
    recognition = new SR();
    recognition.lang = navigator.language || "en-US"; // dictate in the UI language
    recognition.interimResults = true; // live partial transcription
    recognition.continuous = false;

    var base = document.querySelector("#chat-input");
    var prefix = base && base.value ? base.value + " " : "";

    recognition.onstart = function () {
      listening = true;
      setButtonState(btn, true);
    };
    recognition.onerror = function () {
      listening = false;
      setButtonState(btn, false);
    };
    recognition.onend = function () {
      listening = false;
      setButtonState(btn, false);
    };
    recognition.onresult = function (event) {
      var transcript = "";
      for (var i = 0; i < event.results.length; i++) {
        transcript += event.results[i][0].transcript;
      }
      setComposerText(prefix + transcript);
    };
    recognition.start();
  }

  function createMicButton() {
    var btn = document.createElement("button");
    btn.id = "poc-voice-btn";
    btn.type = "button";
    // Minimalist line mic icon (lucide "mic"), monochrome via currentColor so it
    // matches the composer's other line icons and the send button's style.
    btn.innerHTML =
      '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" ' +
      'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/>' +
      '<path d="M19 10v2a7 7 0 0 1-14 0v-2"/>' +
      '<line x1="12" x2="12" y1="19" y2="22"/></svg>';
    // Inline styles so we don't depend on Chainlit's internal class names.
    btn.style.cssText =
      "display:inline-flex;align-items:center;justify-content:center;" +
      "width:36px;height:36px;border:none;border-radius:9999px;cursor:pointer;" +
      "background:transparent;transition:background .15s,color .15s;";
    setButtonState(btn, false);
    btn.addEventListener("click", function () {
      startListening(btn);
    });
    return btn;
  }

  // Inject the mic button next to the send button. Chainlit is a SPA, so the
  // composer mounts/re-mounts dynamically — we (re)inject whenever it's missing.
  function injectButton() {
    if (document.getElementById("poc-voice-btn")) return;
    var submit = document.querySelector("#chat-submit");
    if (!submit || !submit.parentElement) return;
    submit.parentElement.insertBefore(createMicButton(), submit);
  }

  var observer = new MutationObserver(function () {
    injectButton();
  });
  observer.observe(document.body, { childList: true, subtree: true });
  injectButton();
})();
