// Optional "G" in RAG: grounded answer with native citations, streamed from the Claude API.
// The API key is supplied by the visitor and never leaves their browser except to api.anthropic.com.
import Anthropic from '@anthropic-ai/sdk';

export interface Source {
  doc: number;
  title: string;
  text: string;
}

export interface Citation {
  sourceIndex: number;
  citedText: string;
}

export interface AnswerPart {
  text: string;
  citations: Citation[];
}


const SYSTEM = `You answer questions about scientific claims using ONLY the documents provided.
Cite the documents that support each statement. If the documents do not contain the answer,
say so plainly instead of guessing. Answer in 2–5 sentences, in the language of the question.`;

export async function generateAnswer(
  apiKey: string,
  model: string,
  question: string,
  sources: Source[],
  onUpdate: (parts: AnswerPart[]) => void,
  signal?: AbortSignal,
): Promise<AnswerPart[]> {
  const client = new Anthropic({ apiKey, dangerouslyAllowBrowser: true });
  const stream = client.messages.stream(
    {
      model,
      max_tokens: 4000,
      system: SYSTEM,
      output_config: { effort: 'low' },
      messages: [
        {
          role: 'user',
          content: [
            ...sources.map((s) => ({
              type: 'document' as const,
              source: { type: 'text' as const, media_type: 'text/plain' as const, data: s.text },
              title: s.title || `Document ${s.doc}`,
              citations: { enabled: true },
            })),
            { type: 'text' as const, text: question },
          ],
        },
      ],
    },
    { signal },
  );

  const parts: AnswerPart[] = [];
  stream.on('streamEvent', (event) => {
    if (event.type === 'content_block_start' && event.content_block.type === 'text') {
      parts.push({ text: '', citations: [] });
    } else if (event.type === 'content_block_delta' && parts.length) {
      const cur = parts[parts.length - 1];
      if (event.delta.type === 'text_delta') cur.text += event.delta.text;
      else if (event.delta.type === 'citations_delta' && event.delta.citation.type === 'char_location') {
        cur.citations.push({
          sourceIndex: event.delta.citation.document_index,
          citedText: event.delta.citation.cited_text,
        });
      }
    }
    onUpdate(parts.map((p) => ({ ...p, citations: [...p.citations] })));
  });
  const final = await stream.finalMessage();
  if (final.stop_reason === 'refusal') {
    parts.push({ text: '\n[The model declined to answer this request.]', citations: [] });
    onUpdate([...parts]);
  }
  return parts;
}
