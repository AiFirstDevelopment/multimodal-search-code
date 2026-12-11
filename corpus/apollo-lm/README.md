# The corpus: 40 pages of the Apollo LM handbook

**Source.** *Apollo Operations Handbook, Lunar Module, LM 6 and Subsequent, Volume I: Subsystems Data*
(LMA790-3-LM, 15 September 1969), prepared under the direction of the National Aeronautics and Space
Administration, as scanned by the Internet Archive:
[archive.org/details/apollo-operations-handbook-lunar-module-vol-1-sep-69](https://archive.org/details/apollo-operations-handbook-lunar-module-vol-1-sep-69).

**Status.** Prepared by Grumman Aerospace Corporation under NASA's direction; the Internet Archive's item states no
rights. The pages chosen show no insignia, logo or credit line.

| file | what |
|---|---|
| `pages/n<NNN>.jpg` | 40 page images, `NNN` the archive's page index (counted from 0), 1,200 pixels wide, grey |
| `pages.json` | each page's index, kind (`diagram`, `table` or `text`), caption and image path |
| `ocr.json` | the Internet Archive's own OCR text of each page (Tesseract), used in chapters 1, 2 and 13 |
| `readings.json` | each page read into text by a vision model (Claude Opus): text, tables, a description of each diagram; the other road, compared in chapter 13 |
| `other/` | a chart and a slide made from the handbook's tables (chapter 12) |

A page's id in this code is its archive index: page 200 is `pages/n200.jpg`, printed in the handbook as page 2.2-147.
