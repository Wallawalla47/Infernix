// What is typed or attached and not sent, per chat: the composer fills it, and lib/chat.ts keeps a new chat that holds
// some of it (discardDraft).

export interface ComposerDraft {
  text: string;
  images: string[];
}

/** Unsent text and images per chat, kept while the page shows another chat. */
export const composerDrafts = new Map<string, ComposerDraft>();

/** The image reads still running for a chat: a read belongs to the chat it was started in, whichever chat the page shows
 * when it ends. */
export const imageReads = new Map<string, number>();
