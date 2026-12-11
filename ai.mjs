import { GoogleGenAI, ThinkingLevel } from '@google/genai';

function extractAction(rawUrl) {
  try {
    const u = new URL(rawUrl, 'https://localhost');
    const parts = u.pathname.split('/').filter(Boolean);
    return parts[parts.length - 1] || 'chat';
  } catch {
    return 'chat';
  }
}

function cleanTextForSpeech(rawText) {
  return String(rawText || '')
    .replace(/```[\s\S]*?```/g, ' Check the code block on your screen! ')
    .replace(/https?:\/\/\S+/g, '')
    .replace(/[\p{Extended_Pictographic}\uFE0F\u200D\u20E3]/gu, ' ')
    .replace(/[`*_~#>]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 750);
}

function splitTextForTtsChunks(text, maxLen = 165) {
  // Split into natural script segments (Bengali vs Latin) and keep each <= maxLen
  const scriptRuns = text.match(/[\u0980-\u09FF\s,।?!0-9]+|[^\u0980-\u09FF]+/g) || [text];
  const chunks = [];

  for (const rawRun of scriptRuns) {
    const run = rawRun.trim();
    if (!run) continue;
    const tl = /[\u0980-\u09FF]/.test(run) ? 'bn' : 'en';
    const sentences = run.split(/(?<=[.!?।,;:])\s+/);
    let current = '';

    for (const sentence of sentences) {
      const part = sentence.trim();
      if (!part) continue;
      if (!current) {
        if (part.length <= maxLen) {
          current = part;
          continue;
        }
      } else if (current.length + 1 + part.length <= maxLen) {
        current = `${current} ${part}`;
        continue;
      } else {
        chunks.push({ tl, text: current });
        current = '';
        if (part.length <= maxLen) {
          current = part;
          continue;
        }
      }

      // Word-wrap long segments
      const words = part.split(/\s+/);
      for (const word of words) {
        if (!word) continue;
        if (!current) {
          current = word.slice(0, maxLen);
        } else if (current.length + 1 + word.length <= maxLen) {
          current = `${current} ${word}`;
        } else {
          chunks.push({ tl, text: current });
          current = word.slice(0, maxLen);
        }
      }
    }
    if (current) {
      chunks.push({ tl, text: current });
    }
  }
  return chunks.slice(0, 12);
}

async function synthesizeFallbackMp3DataUrl(text) {
  const chunks = splitTextForTtsChunks(text, 165);
  if (chunks.length === 0) return null;

  const mp3Buffers = [];
  for (const chunk of chunks) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 5000);
    try {
      const url = `https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=${chunk.tl}&q=${encodeURIComponent(chunk.text)}`;
      const resp = await fetch(url, {
        signal: ctrl.signal,
        headers: {
          'User-Agent':
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36',
          Referer: 'https://translate.google.com/',
        },
      });
      if (resp.ok) {
        const arrBuf = await resp.arrayBuffer();
        if (arrBuf.byteLength > 128) {
          mp3Buffers.push(Buffer.from(arrBuf));
        }
      }
    } catch {
      // Skip failed chunk and continue with remaining chunks
    } finally {
      clearTimeout(timer);
    }
  }

  if (mp3Buffers.length === 0) return null;
  const combined = Buffer.concat(mp3Buffers);
  return `data:audio/mpeg;base64,${combined.toString('base64')}`;
}

async function transcribeAudioWithFallback(ai, audioBase64, mimeType) {
  const models = [
    { model: 'gemini-4-hydrogen', thinkingLevel: ThinkingLevel.LOW },
    { model: 'gemini-3.5-flash-lite' },
    { model: 'gemini-3.5-transcribe' },
  ];
  let lastErr = null;
  for (const candidate of models) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 8500);
    try {
      const config = { abortSignal: ctrl.signal };
      if (candidate.thinkingLevel) {
        config.thinkingConfig = { thinkingLevel: candidate.thinkingLevel };
      }
      const resp = await ai.models.generateContent({
        model: candidate.model,
        contents: [
          {
            role: 'user',
            parts: [
              { inlineData: { mimeType, data: audioBase64 } },
              {
                text:
                  'Transcribe the exact spoken words verbatim without translating or paraphrasing. ' +
                  'When the speaker says Bengali words (e.g. "ভাই", "কি", "আমার", "হ্যালো", "কেমন আছো"), ALWAYS transcribe Bengali in Bengali script (বাংলা) so voice playback pronounces it properly — NEVER output Hindi Devanagari, Japanese, or Chinese. Keep English words in English. ' +
                  'If there is only silence or noise with no clear speech, return an empty string. Return ONLY the spoken words.',
              },
            ],
          },
        ],
        config,
      });
      const raw = (resp.text || '').trim();
      const cleaned = raw
        .replace(/^[\[(<]?(?:silence|inaudible|noise|no speech|music|blank_audio|empty)[\])>]?$/i, '')
        .replace(/^(?:\.{2,}|[-_—\s]+)$/g, '')
        .trim();
      if (!cleaned || !/[\p{L}\p{N}]/u.test(cleaned)) {
        return '';
      }
      return cleaned;
    } catch (err) {
      lastErr = err;
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error('Could not transcribe voice.');
}

export default async function handler(req) {
  if (req.method === 'OPTIONS') {
    return new Response(null, {
      status: 204,
      headers: {
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Allow-Methods': 'POST, OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type, Authorization',
      },
    });
  }

  if (req.method !== 'POST') {
    return Response.json({ error: 'Method not allowed' }, { status: 405 });
  }

  const authHeader = req.headers.get('authorization') || '';
  if (!authHeader.startsWith('Bearer ') || authHeader.length < 12) {
    return Response.json({ error: 'Authentication required' }, { status: 401 });
  }

  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  const action = extractAction(req.url);

  let body = {};
  try {
    body = await req.json();
  } catch {
    return Response.json({ error: 'Invalid JSON request body.' }, { status: 400 });
  }

  const allowedVoices = ['Puck', 'Charon', 'Kore', 'Fenrir', 'Zephyr'];
  const requestedVoice = String(body.voiceName || 'Puck');
  const voiceName = allowedVoices.includes(requestedVoice) ? requestedVoice : 'Puck';

  if (action === 'tts') {
    const speakable = cleanTextForSpeech(body.text);
    if (!speakable) {
      return Response.json({ error: 'Text is required for voice synthesis.' }, { status: 400 });
    }

    if (apiKey && apiKey !== 'MY_GEMINI_API_KEY') {
      const ttsAi = new GoogleGenAI({
        apiKey,
        apiVersion: 'v1beta',
        httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
      });
      for (const ttsModel of ['gemini-3.8-flash-lite-tts', 'gemini-3.8-flash-tts']) {
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 5500);
        try {
          const resp = await ttsAi.models.generateContent({
            model: ttsModel,
            contents: [
              {
                role: 'user',
                parts: [
                  {
                    text: speakable,
                    speechMetadata: {
                      style: 'Lively, witty, warm Apple Siri-like conversational voice assistant',
                    },
                  },
                ],
              },
            ],
            config: {
              abortSignal: ctrl.signal,
              responseModalities: ['AUDIO'],
              speechConfig: {
                voiceConfig: { prebuiltVoiceConfig: { voiceName } },
              },
            },
          });
          const inline = resp.candidates?.[0]?.content?.parts?.[0]?.inlineData;
          if (inline?.data) {
            return Response.json({
              audioDataUrl: `data:${inline.mimeType || 'audio/wav'};base64,${inline.data}`,
            });
          }
        } catch {
          // Try next model or MP3 fallback below
        } finally {
          clearTimeout(timer);
        }
      }
    }

    const fallbackUrl = await synthesizeFallbackMp3DataUrl(speakable);
    if (fallbackUrl) {
      return Response.json({ audioDataUrl: fallbackUrl });
    }
    return Response.json({ error: 'Could not synthesize voice.' }, { status: 502 });
  }

  if (action === 'tts-stream') {
    const speakable = cleanTextForSpeech(body.text);
    if (!speakable) {
      return Response.json({ error: 'Text is required for voice synthesis.' }, { status: 400 });
    }

    const encoder = new TextEncoder();
    const stream = new ReadableStream({
      async start(controller) {
        let emittedPcm = false;

        if (apiKey && apiKey !== 'MY_GEMINI_API_KEY') {
          const ttsAi = new GoogleGenAI({
            apiKey,
            apiVersion: 'v1beta',
            httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
          });

          for (const ttsModel of ['gemini-3.8-flash-lite-tts', 'gemini-3.8-flash-tts']) {
            const ctrl = new AbortController();
            const firstChunkTimer = setTimeout(() => {
              if (!emittedPcm) ctrl.abort();
            }, 3000);
            const totalTimer = setTimeout(() => ctrl.abort(), 14_000);
            try {
              const respStream = await ttsAi.models.generateContentStream({
                model: ttsModel,
                contents: [
                  {
                    role: 'user',
                    parts: [
                      {
                        text: speakable,
                        speechMetadata: {
                          style: 'Lively, witty, warm Apple Siri-like conversational voice assistant',
                        },
                      },
                    ],
                  },
                ],
                config: {
                  abortSignal: ctrl.signal,
                  responseModalities: ['AUDIO'],
                  speechConfig: {
                    voiceConfig: { prebuiltVoiceConfig: { voiceName } },
                  },
                },
              });
              for await (const chunk of respStream) {
                const data = chunk.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
                if (data) {
                  if (!emittedPcm) clearTimeout(firstChunkTimer);
                  emittedPcm = true;
                  controller.enqueue(encoder.encode(`data: ${JSON.stringify({ pcm: data })}\n\n`));
                }
              }
              if (emittedPcm) {
                controller.enqueue(encoder.encode(`data: ${JSON.stringify({ done: true })}\n\n`));
                controller.close();
                return;
              }
            } catch {
              if (emittedPcm) {
                controller.enqueue(encoder.encode(`data: ${JSON.stringify({ done: true })}\n\n`));
                controller.close();
                return;
              }
            } finally {
              clearTimeout(firstChunkTimer);
              clearTimeout(totalTimer);
            }
          }
        }

        // Fast, guaranteed real MP3 fallback when Gemini TTS isn't exposed on Netlify AI Gateway
        const fallbackUrl = await synthesizeFallbackMp3DataUrl(speakable);
        if (fallbackUrl) {
          controller.enqueue(encoder.encode(`data: ${JSON.stringify({ audioDataUrl: fallbackUrl })}\n\n`));
          controller.enqueue(encoder.encode(`data: ${JSON.stringify({ done: true })}\n\n`));
        } else {
          controller.enqueue(encoder.encode(`data: ${JSON.stringify({ error: 'Could not stream voice.' })}\n\n`));
        }
        controller.close();
      },
    });

    return new Response(stream, {
      status: 200,
      headers: {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
      },
    });
  }

  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return Response.json(
      { error: 'GEMINI_API_KEY is not set in Netlify Environment Variables.' },
      { status: 503 },
    );
  }

  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });

  if (action === 'transcribe') {
    const audioBase64 = String(body.audioBase64 || '').trim();
    const mimeType = String(body.mimeType || 'audio/webm').split(';')[0].trim() || 'audio/webm';
    if (!audioBase64) {
      return Response.json({ error: 'Audio recording is required.' }, { status: 400 });
    }
    try {
      const cleaned = await transcribeAudioWithFallback(ai, audioBase64, mimeType);
      return Response.json({ text: cleaned });
    } catch (err) {
      return Response.json(
        { error: err instanceof Error ? err.message : 'Could not transcribe voice.' },
        { status: 502 },
      );
    }
  }

  if (action === 'image') {
    const prompt = String(body.prompt || '').trim();
    if (!prompt) {
      return Response.json({ error: 'Image prompt is required.' }, { status: 400 });
    }
    const safeTitle = prompt.slice(0, 64).replace(/[<>&"']/g, '');
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="800" height="500" viewBox="0 0 800 500"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#dc2626"/><stop offset="100%" stop-color="#0f172a"/></linearGradient></defs><rect width="800" height="500" rx="28" fill="url(#g)"/><text x="50%" y="48%" text-anchor="middle" fill="#ffffff" font-family="system-ui, sans-serif" font-size="26" font-weight="700">redox ai</text><text x="50%" y="56%" text-anchor="middle" fill="#e2e8f0" font-family="system-ui, sans-serif" font-size="16">${safeTitle}</text></svg>`;
    return Response.json({
      imageDataUrl: `data:image/svg+xml;base64,${Buffer.from(svg, 'utf-8').toString('base64')}`,
      caption: prompt,
      filename: 'redox-ai-art',
    });
  }

  if (action === 'voice-turn') {
    const audioBase64 = String(body.audioBase64 || '').trim();
    const mimeType = String(body.mimeType || 'audio/webm').split(';')[0].trim() || 'audio/webm';
    if (!audioBase64) {
      return Response.json({ error: 'Audio recording is required.' }, { status: 400 });
    }
    const rawHistory = Array.isArray(body.history) ? body.history : [];
    const rawLoc = body.userLocation;
    const locHint =
      rawLoc &&
      typeof rawLoc.latitude === 'number' &&
      Number.isFinite(rawLoc.latitude) &&
      typeof rawLoc.longitude === 'number' &&
      Number.isFinite(rawLoc.longitude)
        ? ` User GPS: (${rawLoc.latitude.toFixed(4)}, ${rawLoc.longitude.toFixed(4)}).`
        : '';

    const encoder = new TextEncoder();
    const stream = new ReadableStream({
      async start(controller) {
        try {
          const spokenText = await transcribeAudioWithFallback(ai, audioBase64, mimeType);
          if (!spokenText) {
            controller.enqueue(encoder.encode(`data: ${JSON.stringify({ empty: true })}\n\n`));
            controller.close();
            return;
          }
          controller.enqueue(encoder.encode(`data: ${JSON.stringify({ transcript: spokenText })}\n\n`));

          const voiceContents = [];
          for (const h of rawHistory.slice(-8)) {
            const role = h?.role === 'model' ? 'model' : 'user';
            const txt = typeof h?.text === 'string' ? h.text.trim() : '';
            if (txt && !(voiceContents.length === 0 && role === 'model')) {
              voiceContents.push({ role, parts: [{ text: txt }] });
            }
          }
          voiceContents.push({ role: 'user', parts: [{ text: spokenText }] });

          const respStream = await ai.models.generateContentStream({
            model: 'gemini-4-hydrogen',
            contents: voiceContents,
            config: {
              systemInstruction:
                'You are redox ai, a fast, friendly Apple Siri-style voice assistant inside redsms (made by redox). ' +
                'Answer directly and naturally in 1 to 3 short spoken sentences (under 55 words) with NO markdown, NO bullet lists, NO emojis. ' +
                'Reply in the exact language the user spoke: if Bengali, write clear natural Bengali script (বাংলা) so text-to-speech pronounces every word accurately; if English, write natural English.' +
                locHint,
              thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            },
          });
          for await (const chunk of respStream) {
            const piece = chunk.text || '';
            if (piece) {
              controller.enqueue(encoder.encode(`data: ${JSON.stringify({ chunk: piece })}\n\n`));
            }
          }
          controller.enqueue(encoder.encode(`data: ${JSON.stringify({ done: true })}\n\n`));
        } catch (err) {
          const msg = err instanceof Error ? err.message : 'Could not complete voice turn.';
          controller.enqueue(encoder.encode(`data: ${JSON.stringify({ error: msg })}\n\n`));
        } finally {
          controller.close();
        }
      },
    });
    return new Response(stream, {
      status: 200,
      headers: {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
      },
    });
  }

  // Default: chat
  const rawMessages = Array.isArray(body.messages) ? body.messages : [];
  const contents = [];
  for (const item of rawMessages.slice(-14)) {
    const role = item?.role === 'model' ? 'model' : 'user';
    const parts = [];
    if (typeof item?.imageDataUrl === 'string') {
      const m = /^data:(image\/[a-zA-Z0-9+.-]+);base64,(.+)$/.exec(item.imageDataUrl);
      if (m && !m[1].includes('svg')) {
        parts.push({ inlineData: { mimeType: m[1], data: m[2] } });
      }
    }
    const text = typeof item?.text === 'string' ? item.text.trim() : '';
    if (text) parts.push({ text });
    if (parts.length > 0 && !(contents.length === 0 && role === 'model')) {
      contents.push({ role, parts });
    }
  }

  if (contents.length === 0) {
    return Response.json({ error: 'Please write a message for redox ai.' }, { status: 400 });
  }

  const systemInstruction =
    'You are redox ai, the fast, witty, helpful best-friend AI assistant inside the redsms app (made by redox). ' +
    'Answer directly and clearly in the exact language or script the user writes in (Bengali, Banglish, or English).';

  const wantStream = Boolean(body.stream);
  if (wantStream) {
    const encoder = new TextEncoder();
    const stream = new ReadableStream({
      async start(controller) {
        try {
          const respStream = await ai.models.generateContentStream({
            model: 'gemini-4-hydrogen',
            contents,
            config: {
              systemInstruction,
              thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            },
          });
          for await (const chunk of respStream) {
            const piece = chunk.text || '';
            if (piece) {
              controller.enqueue(encoder.encode(`data: ${JSON.stringify({ chunk: piece })}\n\n`));
            }
          }
          controller.enqueue(encoder.encode(`data: ${JSON.stringify({ done: true })}\n\n`));
        } catch (err) {
          const msg = err instanceof Error ? err.message : 'Failed to reach redox ai.';
          controller.enqueue(encoder.encode(`data: ${JSON.stringify({ error: msg })}\n\n`));
        } finally {
          controller.close();
        }
      },
    });
    return new Response(stream, {
      status: 200,
      headers: {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
      },
    });
  }

  try {
    const resp = await ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents,
      config: {
        systemInstruction,
        thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
      },
    });
    return Response.json({ reply: (resp.text || '').trim() });
  } catch (err) {
    return Response.json(
      { error: err instanceof Error ? err.message : 'Failed to reach redox ai.' },
      { status: 502 },
    );
  }
}
