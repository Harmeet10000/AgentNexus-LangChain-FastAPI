declare module "bun:test" {
  export function afterEach(run: () => void | Promise<void>): void;
  export function beforeEach(run: () => void | Promise<void>): void;
  export function describe(name: string, run: () => void | Promise<void>): void;
  export function it(name: string, run: () => void | Promise<void>): void;
  export function test(name: string, run: () => void | Promise<void>): void;
  export function expect<T>(actual: T): {
    toBe(expected: unknown): void;
    toContain(expected: unknown): void;
    resolves: { toBe(expected: unknown): void };
    rejects: { toBe(expected: unknown): void };
  };
}
