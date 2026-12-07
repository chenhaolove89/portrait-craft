import { describe, expect, it } from "vitest";
import { parseDroppedFileUrl, parseDroppedUriList } from "./fileDrop";

describe("dropped file URL parsing", () => {
  it("preserves POSIX slashes and decodes percent-encoded characters", () => {
    expect(parseDroppedFileUrl("file:///home/photographer/portrait.jpg")).toBe("/home/photographer/portrait.jpg");
    expect(parseDroppedFileUrl("file:///Users/alice/My%20Photos/DSC_001%23raw.ARW")).toBe("/Users/alice/My Photos/DSC_001#raw.ARW");
    expect(parseDroppedFileUrl("file://localhost/home/photographer/portrait.jpg")).toBe("/home/photographer/portrait.jpg");
    expect(parseDroppedFileUrl("/home/photographer/direct.jpg")).toBe("/home/photographer/direct.jpg");
  });

  it("normalizes Windows drive-letter file URLs and preserves direct Windows paths", () => {
    expect(parseDroppedFileUrl("file:///C:/Users/Alice/portrait.jpg")).toBe("C:\\Users\\Alice\\portrait.jpg");
    expect(parseDroppedFileUrl("file:///D%3A/Studio/My%20Shoot/01.CR3")).toBe("D:\\Studio\\My Shoot\\01.CR3");
    expect(parseDroppedFileUrl("file://localhost/E:/raw/frame.dng")).toBe("E:\\raw\\frame.dng");
    expect(parseDroppedFileUrl("D:\\Studio\\direct.jpg")).toBe("D:\\Studio\\direct.jpg");
  });

  it("rejects remote/UNC network paths and ignores comments or blank lines in uri-list", () => {
    expect(parseDroppedFileUrl("file://server/share/portrait.jpg")).toBeNull();
    expect(parseDroppedFileUrl("file:////server/share/portrait.jpg")).toBeNull();
    expect(parseDroppedFileUrl("//server/share/portrait.jpg")).toBeNull();
    expect(parseDroppedFileUrl("\\\\server\\share\\portrait.jpg")).toBeNull();

    const uriList = [
      "# comment",
      "",
      "file:///home/photographer/portrait.jpg",
      "file:///C:/Users/Alice/portrait.jpg",
      "file://server/share/blocked.jpg",
    ].join("\r\n");
    expect(parseDroppedUriList(uriList)).toEqual([
      "/home/photographer/portrait.jpg",
      "C:\\Users\\Alice\\portrait.jpg",
    ]);
  });
});
