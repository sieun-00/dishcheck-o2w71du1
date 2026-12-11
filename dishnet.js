// 그릇 판별 모델 v2 (own_v2_final) — TensorFlow.js 로 직접 구현한 SigLIP ViT-B/16 + 어텐션 풀링 + 3분류.
// 가중치: model/manifest.json + model/w_*.bin (int4, 64개씩 묶어 fp16 배율; 08_export_web_weights.py 가 만듦)
// 입력: [224, 224, 3] RGB, (x/255 - 0.5) / 0.5    출력: [clean, food, bubble] 확률
(function (root) {
  "use strict";

  function f16ToF32(u16) {
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) {
      const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
      out[i] = e === 0 ? s * 5.960464477539063e-8 * f
        : e === 31 ? (f ? NaN : s * Infinity)
        : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return out;
  }

  function dequantQ4(buf, e) {
    const [o, i] = e.shape, G = e.group, ng = i / G;
    const packed = new Uint8Array(buf, e.offset, e.nbytes);
    const sc = f16ToF32(new Uint16Array(buf, e.soffset, e.snbytes / 2));
    const out = new Float32Array(o * i);
    for (let r = 0; r < o; r++) {
      for (let g = 0; g < ng; g++) {
        const s = sc[r * ng + g], base = r * i + g * G, pb = base >> 1;
        for (let j = 0; j < G; j += 2) {
          const b = packed[pb + (j >> 1)];
          out[base + j] = ((b & 15) - 8) * s;
          out[base + j + 1] = ((b >> 4) - 8) * s;
        }
      }
    }
    return out;
  }

  // fetchBytes(name) → Promise<ArrayBuffer>; onProgress(0..1)
  async function load(tf, fetchJson, fetchBytes, onProgress) {
    const man = await fetchJson("manifest.json");
    const all = new Uint8Array(man.total_bytes);
    let off = 0;
    for (const fn of man.files) {
      const part = new Uint8Array(await fetchBytes(fn));
      all.set(part, off);
      off += part.length;
      if (onProgress) onProgress(off / man.total_bytes);
    }
    const W = {};
    for (const e of man.tensors) {
      const data = e.dtype === "q4" ? dequantQ4(all.buffer, e) : new Float32Array(all.buffer.slice(e.offset, e.offset + e.nbytes));
      W[e.name] = tf.tensor(data, e.shape, "float32");
    }
    return { tf, W, man };
  }

  function predict(model, hwc) {
    const { tf, W } = model;
    return tf.tidy(() => {
      const lin = (x, n) => tf.add(tf.matMul(x, W[n + ".w"], false, true), W[n + ".b"]);
      const ln = (x, n) => {
        const m = tf.moments(x, -1, true);
        return x.sub(m.mean).mul(tf.rsqrt(m.variance.add(1e-6))).mul(W[n + ".g"]).add(W[n + ".b"]);
      };
      const gelu = (x) => x.mul(0.5).mul(tf.tanh(x.add(x.mul(x).mul(x).mul(0.044715)).mul(0.7978845608028654)).add(1));
      const mha = (q, k, v) => {
        const H = 12, d = 64, Lq = q.shape[0], Lk = k.shape[0];
        const qh = q.reshape([Lq, H, d]).transpose([1, 0, 2]);
        const kh = k.reshape([Lk, H, d]).transpose([1, 0, 2]);
        const vh = v.reshape([Lk, H, d]).transpose([1, 0, 2]);
        const a = tf.softmax(tf.matMul(qh, kh, false, true).mul(0.125), -1);
        return tf.matMul(a, vh).transpose([1, 0, 2]).reshape([Lq, H * d]);
      };
      // 16×16 조각 196개, 조각 안 순서는 (색, 세로, 가로) — PyTorch conv 가중치와 같은 순서
      let x = hwc.reshape([14, 16, 14, 16, 3]).transpose([0, 2, 4, 1, 3]).reshape([196, 768]);
      x = lin(x, "patch").add(W.pos);
      for (let l = 0; l < 12; l++) {
        const h = ln(x, `L${l}.ln1`);
        x = x.add(lin(mha(lin(h, `L${l}.q`), lin(h, `L${l}.k`), lin(h, `L${l}.v`)), `L${l}.o`));
        const h2 = ln(x, `L${l}.ln2`);
        x = x.add(lin(gelu(lin(h2, `L${l}.fc1`)), `L${l}.fc2`));
      }
      x = ln(x, "post");
      let h = lin(mha(lin(W.probe, "H.q"), lin(x, "H.k"), lin(x, "H.v")), "H.o");
      h = h.add(lin(gelu(lin(ln(h, "H.ln"), "H.fc1")), "H.fc2"));
      return tf.softmax(lin(h, "cls")).reshape([3]);
    });
  }

  root.DishNet = { load, predict };
})(typeof globalThis !== "undefined" ? globalThis : this);
