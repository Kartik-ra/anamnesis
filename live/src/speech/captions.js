// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Words travel as text: speech recognition on the sender, optional on-device translation
// on the receiver (Chrome's built-in Translator API, free, no server).
// Note: Chrome's Web Speech recognition itself uses Google's speech service.

export class CaptionSender {
  constructor({ onFinal, onInterim }) {
    const SR = self.SpeechRecognition || self.webkitSpeechRecognition;
    this.supported = !!SR;
    this.active = false;
    if (!SR) return;
    this.rec = new SR();
    this.rec.continuous = true;
    this.rec.interimResults = true;
    this.rec.onresult = (ev) => {
      for (let k = ev.resultIndex; k < ev.results.length; k++) {
        const r = ev.results[k];
        const text = r[0].transcript.trim();
        if (!text) continue;
        if (r.isFinal) onFinal(text);
        else onInterim(text);
      }
    };
    this.rec.onend = () => {
      if (this.active) {
        try { this.rec.start(); } catch { /* already restarting */ }
      }
    };
  }

  start(lang = 'en-IN') {
    if (!this.supported || this.active) return;
    this.rec.lang = lang;
    this.active = true;
    this.rec.start();
  }

  stop() {
    this.active = false;
    if (this.rec) this.rec.stop();
  }
}

export async function makeTranslator(sourceLanguage, targetLanguage, onProgress) {
  if (sourceLanguage === targetLanguage) return null;
  if (!('Translator' in self)) throw new Error('This browser has no built-in Translator API (needs Chrome 138+ on desktop).');
  const availability = await self.Translator.availability({ sourceLanguage, targetLanguage });
  if (availability === 'unavailable') throw new Error(`Translation ${sourceLanguage} → ${targetLanguage} is not available on this device.`);
  return self.Translator.create({
    sourceLanguage,
    targetLanguage,
    monitor(m) {
      m.addEventListener('downloadprogress', (e) => onProgress && onProgress(e.loaded));
    },
  });
}
