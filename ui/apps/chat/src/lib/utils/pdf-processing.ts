/**
 * PDF processing utilities using PDF.js
 * Handles PDF text extraction and image conversion in the browser
 */

import { PDF_RENDERING } from '#lib/constants/index.ts';
import { MimeTypeApplication, MimeTypeImage } from '#lib/enums/index.ts';
import { clampPdfDpi, pdfDpiToScale } from '#lib/utils/pdf-dpi.ts';
import { browser } from '$app/env';
import type { PDFDocumentProxy, PDFPageProxy } from 'pdfjs-dist';
import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';

let pdfjsModule: Promise<typeof import('pdfjs-dist')> | undefined;

// pdf.js and its worker are files of their own, so the app loads them only when it opens a PDF
function loadPdfjs(): Promise<typeof import('pdfjs-dist')> {
	pdfjsModule ??= import('pdfjs-dist').then((pdfjs) => {
		pdfjs.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

		return pdfjs;
	});

	return pdfjsModule;
}

/**
 * Convert a File object to ArrayBuffer for PDF.js processing
 * @param file - The PDF file to convert
 * @returns Promise resolving to the file's ArrayBuffer
 */
async function getFileAsBuffer(file: File): Promise<ArrayBuffer> {
	return new Promise((resolve, reject) => {
		const reader = new FileReader();

		reader.onload = (event) => {
			if (event.target?.result) {
				resolve(event.target.result as ArrayBuffer);
			} else {
				reject(new Error('Failed to read file.'));
			}
		};
		reader.onerror = () => {
			reject(new Error('Failed to read file.'));
		};
		reader.readAsArrayBuffer(file);
	});
}

/**
 * The PDF's own text page by page, for a PDF sent as page images: "[Page N]" before each page and an end line, or
 * an empty string when it has no usable text layer, as a scan has none.
 * @param file - The PDF file to process
 * @returns Promise resolving to the text layer, or ''
 */
export async function convertPDFToTextLayer(file: File): Promise<string> {
	if (!browser) {
		return '';
	}

	try {
		const buffer = await getFileAsBuffer(file);
		const pdf = await pdfjs.getDocument({ data: buffer }).promise;
		const pages: string[] = [];

		for (let i = 1; i <= pdf.numPages; i++) {
			const page = await pdf.getPage(i);
			const content = await page.getTextContent();
			// eslint-disable-next-line @typescript-eslint/no-explicit-any
			const text = content.items.map((item: any) => (item.str ?? '') + (item.hasEOL ? '\n' : ' ')).join('');
			pages.push(text.replace(/[ \t]+\n/g, '\n').trim());
		}

		if (pages.join('').replace(/\s/g, '').length < 80) {
			return '';
		}

		return pages.map((text, i) => `[Page ${i + 1}]\n${text}`).join('\n') + '\n[End of text layer]';
	} catch (error) {
		console.warn('Could not read the PDF text layer:', error);

		return '';
	}
}

/**
 * Extract text content from a PDF file
 * @param file - The PDF file to process
 * @returns Promise resolving to the extracted text content
 */
export async function convertPDFToText(file: File): Promise<string> {
	if (!browser) {
		throw new Error('PDF processing is only available in the browser');
	}

	try {
		const [pdfjs, buffer] = await Promise.all([loadPdfjs(), getFileAsBuffer(file)]);
		const pdf = await pdfjs.getDocument({ data: buffer }).promise;
		const numPages = pdf.numPages;
		const textContentPromises: Promise<TextContent>[] = [];

		for (let i = 1; i <= numPages; i++) {
			// eslint-disable-next-line @typescript-eslint/no-explicit-any
			textContentPromises.push(pdf.getPage(i).then((page: any) => page.getTextContent()));
		}

		const textContents = await Promise.all(textContentPromises);
		const textItems = textContents.flatMap((textContent: TextContent) =>
			textContent.items.map((item) => item.str ?? '')
		);

		return textItems.join('\n');
	} catch (error) {
		console.error('Error converting PDF to text:', error);

		throw new Error(
			`Failed to convert PDF to text: ${error instanceof Error ? error.message : 'Unknown error'}`,
			{ cause: error }
		);
	}
}

/**
 * Convert PDF pages to PNG images as data URLs
 * @param file - The PDF file to convert
 * @param megapixels - Size each page is drawn at, as the image size setting lets it reach the model (default: scale 1.5)
 * @returns Promise resolving to array of PNG data URLs
 */
export async function convertPDFToImage(file: File, megapixels: number = 0): Promise<string[]> {
	if (!browser) {
		throw new Error('PDF processing is only available in the browser');
	}

	try {
		const [pdfjs, buffer] = await Promise.all([loadPdfjs(), getFileAsBuffer(file)]);
		const doc = await pdfjs.getDocument({ data: buffer }).promise;
		const pages: Promise<string>[] = [];

		for (let i = 1; i <= doc.numPages; i++) {
			const page = await doc.getPage(i);
			const base = page.getViewport({ scale: 1 });
			// a scan's figures need the pixels the setting allows; scale 1.5 makes a letter page 1.1 MP
			const scale =
				megapixels > 0
					? Math.max(1.5, Math.sqrt((megapixels * 1e6) / (base.width * base.height)))
					: 1.5;
			const viewport = page.getViewport({ scale });
			const canvas = document.createElement('canvas');
			const ctx = canvas.getContext('2d');

			canvas.width = viewport.width;
			canvas.height = viewport.height;

			if (!ctx) {
				throw new Error('Failed to get 2D context from canvas');
			}

			const task = page.render({
				canvas: canvas,
				canvasContext: ctx,
				viewport: viewport
			});

			pages.push(
				task.promise.then(() => {
					// a page drawn large is a scan photo by now: JPEG keeps it a few times smaller than PNG
					return scale > 1.5
						? canvas.toDataURL(MimeTypeImage.JPEG, 0.92)
						: canvas.toDataURL(MimeTypeImage.PNG);
				})
			);
		}

	return (await Promise.all(pageTexts)).join('\n');
}

/**
 * Extract text content from a PDF file
 * @param file - The PDF file to process
 * @returns Promise resolving to the extracted text content
 */
export async function convertPdfToText(file: File): Promise<string> {
	if (!browser) {
		throw new Error('PDF processing is only available in the browser');
	}

	try {
		const [pdfjs, buffer] = await Promise.all([loadPdfjs(), getFileAsBuffer(file)]);
		const pdf = await pdfjs.getDocument({ data: buffer }).promise;

		return await extractDocumentText(pdf);
	} catch (error) {
		console.error('Error converting PDF to text:', error);

		throw new Error(
			`Failed to convert PDF to text: ${error instanceof Error ? error.message : 'Unknown error'}`,
			{ cause: error }
		);
	}
}

/**
 * Convert PDF pages to PNG images as data URLs
 * @param file - The PDF file to convert
 * @param dpi - Rendering DPI (default: 108, the scale the app shipped with)
 * @returns Promise resolving to array of PNG data URLs
 */
export async function convertPdfToImage(
	file: File,
	dpi: number = PDF_RENDERING.DEFAULT_DPI
): Promise<string[]> {
	if (!browser) {
		throw new Error('PDF processing is only available in the browser');
	}

	try {
		const [pdfjs, buffer] = await Promise.all([loadPdfjs(), getFileAsBuffer(file)]);
		const doc = await pdfjs.getDocument({ data: buffer }).promise;
		const pages: Promise<string>[] = [];
		const scale = pdfDpiToScale(clampPdfDpi(dpi));

		for (let i = 1; i <= doc.numPages; i++) {
			const page = await doc.getPage(i);

			pages.push(renderPageToDataUrl(page, scale));
		}

		return await Promise.all(pages);
	} catch (error) {
		console.error('Error converting PDF to images:', error);

		throw new Error(
			`Failed to convert PDF to images: ${error instanceof Error ? error.message : 'Unknown error'}`,
			{ cause: error }
		);
	}
}

/** What one reading of a PDF gives the chat form: its text, its pages, and a thumbnail. */
export interface PdfTextAndThumbnail {
	/** Pages in the document, so a thumbnail can say how much more there is behind it. */
	pageCount: number;
	/** First page as a PNG data URL; absent when that page cannot be drawn. */
	thumbnail?: string;
	textContent: string;
}

/**
 * Read a PDF's text and draw its first page as a thumbnail, from one parse of the file.
 *
 * The chat form wants both for an attached PDF: the text a PDF sent as images keeps for the
 * preview's Text view, and the drawing its chip shows. Parsing a large PDF twice is the slow
 * part of attaching it, so the two share a document here.
 * @param file - The PDF file to read
 * @param thumbnailDpi - DPI the first page is drawn at (default: the thumbnail's own DPI)
 * @returns Promise resolving to the text, the page count and the first page
 */
export async function convertPdfToTextAndThumbnail(
	file: File,
	thumbnailDpi: number = PDF_RENDERING.THUMBNAIL_DPI
): Promise<PdfTextAndThumbnail> {
	if (!browser) {
		throw new Error('PDF processing is only available in the browser');
	}

	try {
		const [pdfjs, buffer] = await Promise.all([loadPdfjs(), getFileAsBuffer(file)]);
		const pdf = await pdfjs.getDocument({ data: buffer }).promise;

		let thumbnail: string | undefined;

		// the page before the text: hundreds of pages of words should not hold up the thumbnail
		try {
			thumbnail = await renderPageToDataUrl(
				await pdf.getPage(1),
				pdfDpiToScale(clampPdfDpi(thumbnailDpi))
			);
		} catch (drawError) {
			// a page that will not draw leaves the chip a plain file, text and all
			console.warn('Failed to draw the first PDF page:', drawError);
		}

		return { pageCount: pdf.numPages, textContent: await extractDocumentText(pdf), thumbnail };
	} catch (error) {
		console.error('Error converting PDF to text and thumbnail:', error);

		throw new Error(
			`Failed to convert PDF to text and thumbnail: ${error instanceof Error ? error.message : 'Unknown error'}`,
			{ cause: error }
		);
	}
}

/**
 * Check if a file is a PDF based on its MIME type
 * @param file - The file to check
 * @returns True if the file is a PDF
 */
export function isPdfMimeFile(file: File): boolean {
	return file.type === MimeTypeApplication.PDF;
}

/**
 * Check if a MIME type represents a PDF
 * @param mimeType - The MIME type to check
 * @returns True if the MIME type is application/pdf
 */
export function isApplicationMimeType(mimeType: string): boolean {
	return mimeType === MimeTypeApplication.PDF;
}
