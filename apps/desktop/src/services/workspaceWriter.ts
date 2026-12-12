/** Full snapshots supersede older pending saves. Never race two writes to the same workspace. */
export class WorkspaceWriter<T extends object> {
  private pending: T | null = null;
  private writing: Promise<void> | null = null;

  constructor(private readonly save: (snapshot: T) => Promise<void>) {}

  get dirty(): boolean {
    return this.pending !== null || this.writing !== null;
  }

  stage(snapshot: T): void {
    this.pending = snapshot;
  }

  async flush(): Promise<void> {
    while (this.dirty) {
      if (!this.writing && this.pending) {
        const snapshot = this.pending;
        this.pending = null;
        this.writing = Promise.resolve()
          .then(() => this.save(snapshot))
          .catch((error) => {
            this.pending ??= snapshot;
            throw error;
          })
          .finally(() => { this.writing = null; });
      }
      await this.writing;
    }
  }
}
