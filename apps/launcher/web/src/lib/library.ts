// Configuration ids and the library: a configuration id is an artifact key (its default
// configuration) or `<artifact key>@<8 hex>` (a named one). Instance, activity and incident
// `model_key` fields hold configuration ids.

import type { CatalogEntry, Library, ModelArtifact, ModelConfig } from "./api-types";

/** The folder a Hub adapter repository downloads into, `owner--name` (the launcher's adapter_folder_name): adapters
 * of one rank and module set have the same file names and sizes, so two owners' same-named adapters need folders of
 * their own. */
export function adapterFolderName(repo: string): string {
  const slash = repo.indexOf("/");
  return slash < 0 ? repo : `${repo.slice(0, slash)}--${repo.slice(slash + 1)}`;
}

function repoBaseName(repo: string): string {
  const parts = repo.split("/");
  return (parts[parts.length - 1] || repo).toLowerCase();
}

/** Whether an artifact in the library is this catalog entry's: by the id in its header, whatever its file is called
 * (NInfer-form repositories name their files differently from the repository), else by the repository's name (a
 * version published later, or an older one, has an id of its own). */
function isEntryArtifact(entry: CatalogEntry, item: { key: string; file_name: string; name: string }): boolean {
  if (item.key.toLowerCase() === entry.artifact_id) return true;
  const name = repoBaseName(entry.repo);
  return item.file_name.toLowerCase().startsWith(name) || item.name.toLowerCase() === name;
}

/** The library's artifacts of a catalog model entry. */
export function installedModelsOf(entry: CatalogEntry, library: Library | undefined): ModelArtifact[] {
  return library ? library.models.filter((model) => isEntryArtifact(entry, model)) : [];
}

/** Whether the library already holds this catalog entry's artifact. */
export function inLibrary(entry: CatalogEntry, library: Library | undefined): boolean {
  if (!library) return false;
  if (entry.kind === "drafter") return library.drafters.some((drafter) => isEntryArtifact(entry, drafter));
  return installedModelsOf(entry, library).length > 0;
}

/** Whether the library holds a drafter that serves this entry: the launcher's own compatibility (the drafter's
 * `compatible_models`) with the installed model, or, while the model is not installed, the entry's drafter itself. */
export function hasDrafterFor(entry: CatalogEntry, library: Library | undefined): boolean {
  if (!library || !entry.drafter) return false;
  const installed = installedModelsOf(entry, library);
  if (installed.length > 0) {
    return library.drafters.some((drafter) => installed.some((model) => drafter.compatible_models.includes(model.key)));
  }
  const name = repoBaseName(entry.drafter.repo);
  return library.drafters.some((drafter) => drafter.file_name.toLowerCase().startsWith(name));
}

/** Whether the library holds an n-gram volume that serves this entry: one the launcher finds compatible with the
 * installed model, or, while the model is not installed, one of the entry's own files. */
export function hasNgramVolumeFor(entry: CatalogEntry, library: Library | undefined): boolean {
  if (!library) return false;
  const installed = installedModelsOf(entry, library);
  if (installed.length > 0) {
    return library.ngram_volumes.some((volume) => installed.some((model) => volume.compatible_models.includes(model.key)));
  }
  const files = new Set(entry.ngram_options.map((option) => option.file.toLowerCase()));
  return library.ngram_volumes.some((volume) => files.has(volume.file_name.toLowerCase()));
}

/** Whether a download of this entry starts with its drafter ticked: one the model is meant to run with, not in the
 * library yet. An optional drafter is the user's choice. */
export function preselectsDrafter(entry: CatalogEntry, library: Library | undefined): boolean {
  return entry.drafter !== null && !entry.drafter.optional && !hasDrafterFor(entry, library);
}

/** Whether an entry runs on this PC, by its `needs`: "gpu" (no card of the kind it takes), "vram" or "ram" name what is missing;
 * "unconfirmed": enough memory, but the card's kind could not be read; null: not known. A 24 GB card reports
 * 23.99 GiB and 96 GB of RAM 95.8, so a little less than the size on the box is enough. */
export function fitOnPc(
  needs: CatalogEntry["needs"] | undefined,
  system: { ram_total: number; gpus: readonly { vram_total: number; runs_models: boolean | null }[] } | null | undefined,
): "runs" | "gpu" | "vram" | "ram" | "unconfirmed" | null {
  const vram = system?.gpus[0]?.vram_total ?? 0; // the first is the one the server takes
  if (!needs || !system || vram === 0 || system.ram_total === 0) return null;
  if (system.gpus[0].runs_models === false) return "gpu";
  if (vram < needs.vram_gb * 0.97 * 2 ** 30) return "vram";
  if (system.ram_total < needs.ram_gb * 0.95 * 2 ** 30) return "ram";
  return system.gpus[0].runs_models === null ? "unconfirmed" : "runs";
}

/** The artifact key of a configuration id. */
export function artifactKeyOf(configId: string): string {
  const at = configId.indexOf("@");
  return at < 0 ? configId : configId.slice(0, at);
}

export function isDefaultConfigId(configId: string): boolean {
  return !configId.includes("@");
}

/** The artifact a configuration id belongs to. */
export function findModel(library: Library | null | undefined, configId: string | null | undefined): ModelArtifact | null {
  if (!library || !configId) return null;
  const key = artifactKeyOf(configId);
  return library.models.find((model) => model.key === key) ?? null;
}

/** The configuration with this id, with its artifact. */
export function findConfig(
  library: Library | null | undefined,
  configId: string | null | undefined,
): { model: ModelArtifact; config: ModelConfig } | null {
  const model = findModel(library, configId);
  if (!model || !configId) return null;
  const config = model.configs.find((candidate) => candidate.id === configId);
  return config ? { model, config } : null;
}

/** The id a configuration has now: a chat keeps the one it was given, and an update of the model gives it another
 * (Library.former_ids). An id that leads nowhere is returned as it is. */
export function presentConfigId(library: Library | null | undefined, configId: string): string {
  if (!library || findConfig(library, configId) !== null) return configId;
  const key = artifactKeyOf(configId);
  const now = library.former_ids?.[key];
  if (now === undefined) return configId;
  const present = now + configId.slice(key.length);
  return findConfig(library, present) !== null ? present : configId;
}

/** Every configuration in the library, artifact by artifact (defaults first). */
export function allConfigs(library: Library | null | undefined): { model: ModelArtifact; config: ModelConfig }[] {
  if (!library) return [];
  return library.models.flatMap((model) => model.configs.map((config) => ({ model, config })));
}
