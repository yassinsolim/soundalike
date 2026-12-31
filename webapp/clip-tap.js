// Audio worklet of the home page's "Match a part" tab capture (search.js):
// hands the sound that reaches it to the page as two channels of samples,
// block by block (a mono source is sent as both). It plays nothing and keeps
// nothing.
registerProcessor(
  "clip-tap",
  class extends AudioWorkletProcessor {
    process(inputs) {
      const channels = inputs[0];
      if (channels && channels.length && channels[0].length) {
        const left = channels[0].slice();
        const right = (channels[1] || channels[0]).slice();
        this.port.postMessage([left, right], [left.buffer, right.buffer]);
      }
      return true;
    }
  }
);
