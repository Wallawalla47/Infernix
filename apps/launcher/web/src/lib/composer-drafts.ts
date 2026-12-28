import type { ChatFile } from "./api-types";

// What is typed or attached and not sent, per chat: the composer fills it, and lib/chat.ts keeps a new chat that holds
// some of it (discardDraft).

export interface ComposerDraft {
  text: string;
  images: string[];
  files: ChatFile[];
}

/** Unsent text and attachments per chat, kept while the page shows another chat. */
export const composerDrafts = new Map<string, ComposerDraft>();

/** The file reads still running for a chat: a read belongs to the chat it was started in, whichever chat the page shows
 * when it ends. */
export const attachmentReads = new Map<string, number>();
