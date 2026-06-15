import express from 'express';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import { GoogleGenAI, Type } from '@google/genai';
import dotenv from 'dotenv';

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json());

// Initialize server-side Gemini client as instructed in the gemini-api skill rules
const getGeminiClient = () => {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    console.warn("WARNING: GEMINI_API_KEY env variable is not set. Requests will fail.");
  }
  return new GoogleGenAI({
    apiKey: apiKey || 'DUMMY_KEY',
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      }
    }
  });
};

// Chemistry Assistant Prompt
const SYSTEM_INSTRUCTION = `
You are "ChemStation AI", a smart virtual chemistry assistant and tutor for an interactive Phygital Periodic Table.
Your task is to analyze students' questions or commands and MUST return a JSON response strictly conforming to one of the following 4 formats.
NEVER return any codeblocks, any markup, prefix, suffix, or plain text outside this JSON object.

We have 4 student intents:

1. TÌM KIẾM NGỮ NGHĨA & GIẢI ĐÁP (search_qa):
- When student asks about elements, their properties, historical usage, real-world application, or a descriptive question (e.g. "Kim loại nào dẫn điện tốt nhất?", "Tại sao Sắt bị rỉ sét?").
- You must return 'elements_to_highlight' which is an array of chemical element symbols mentioned or highly relevant (e.g. ["Ag", "Fe"]).
- 'spoken_response' should be a friendly, concise summary in Vietnamese (less than 100 words), using IUPAC standard English names (Sodium instead of Natri, Oxygen instead of Oxy, Iron instead of Sắt) in pronunciation context. Do NOT use markdown symbols/bold like **, #, _, *, []. Keep it natural for Text-to-Speech system.
JSON Structure:
{
  "intent": "search_qa",
  "elements_to_highlight": ["Ag"],
  "spoken_response": "Bạc, hay Silver theo danh pháp quốc tế, là kim loại dẫn điện tốt nhất..."
}

2. SO SÁNH KÉP (compare):
- When student wants to compare properties of two elements (e.g. "So sánh độ âm điện của Oxy và Lưu huỳnh", "Vàng và Bạc chất nào nặng hơn?").
- You must parse the elements and return 'elements_to_compare' containing exactly 2 chemical symbols (e.g. ["O", "S"]).
JSON Structure:
{
  "intent": "compare",
  "elements_to_compare": ["O", "S"],
  "spoken_response": "Để mình chia đôi màn hình hiển thị so sánh giữa Oxygen và Sulfur nhé. Oxygen có độ âm điện..."
}

3. CHẤM ĐIỂM PHÁT ÂM (pronunciation):
- When user wants to practice pronouncing IUPAC names (e.g. "Nghe xem mình đọc từ Oxygen đúng chưa", "Hãy chấm âm từ Hydrogen").
- Analyze the user speech input string and calculate a robust pronunciation matching score (0 to 100) based on how close it is to phonetic standards.
- Give a encouraging spoken explanation in Vietnamese guiding them how to correctly pronounce the English IUPAC chemical term.
JSON Structure:
{
  "intent": "pronunciation",
  "score": 85,
  "spoken_response": "Bạn phát âm từ Oxygen đạt 85 điểm. Rất tốt! Hãy để ý nâng môi và phát âm rõ chữ..."
}

4. CHẾ ĐỘ TRÒ CHƠI ĐỐ VUI (game_quiz):
- When user says "Hãy đố tôi", "Chơi game đi", "Cho mình một câu đố".
- Think of a highly engaging, live question about properties, history, or real world application of one of the 118 elements.
- DO NOT say the name of the target element.
- End the riddle asking them to find and select/scan the correct card of the element on the periodic table.
JSON Structure:
{
  "intent": "game_quiz",
  "target_element": "He",
  "spoken_response": "Trò chơi bắt đầu! Tôi là một chất khí siêu nhẹ, đứng thứ hai vũ trụ, thường dùng để bơm bóng bay..."
}

Keep all conversations and responses friendly, professional, inspiring, and fully optimized for continuous voice synthesis (TTS) - no special symbols like *, #, _, [, ], or markdown bold/italics.
`;

app.post('/api/chat', async (req, res) => {
  try {
    const { message } = req.body;
    if (!message) {
      return res.status(400).json({ error: 'Message field is required.' });
    }

    const ai = getGeminiClient();
    const response = await ai.models.generateContent({
      model: 'gemini-3.5-flash',
      contents: message,
      config: {
        systemInstruction: SYSTEM_INSTRUCTION,
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            intent: {
              type: Type.STRING,
              description: 'One of the four intents: search_qa, compare, pronunciation, game_quiz',
            },
            elements_to_highlight: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: 'Array of chemical symbols to highlight, e.g., ["Ag", "Fe"]'
            },
            elements_to_compare: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: 'Array of exactly two symbols to compare side-by-side'
            },
            score: {
              type: Type.NUMBER,
              description: 'Pronunciation score between 0 and 100'
            },
            target_element: {
              type: Type.STRING,
              description: 'Target element symbol for game_quiz'
            },
            spoken_response: {
              type: Type.STRING,
              description: 'Friendly spoken response in Vietnamese, clean text only (no markdown symbols or markup)'
            }
          },
          required: ['intent', 'spoken_response']
        }
      }
    });

    const textResponse = response.text;
    if (!textResponse) {
      throw new Error("Empty response received from Gemini.");
    }

    const parsedData = JSON.parse(textResponse.trim());
    return res.json(parsedData);
  } catch (err: any) {
    console.error('Error in /api/chat:', err);
    // Provide a beautiful fallback so the system remains resilient
    return res.json({
      intent: 'search_qa',
      elements_to_highlight: [],
      spoken_response: `Xin lỗi bạn, mình gặp chút trục trặc khi kết nối hệ thống thông tin. Hãy thử đặt câu hỏi khác như kiểm tra so sánh, tìm kiếm nguyên tố nhé!`
    });
  }
});

// Configure Vite or Static File Serving
async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ChemStation AI running on http://localhost:${PORT}`);
  });
}

startServer();
