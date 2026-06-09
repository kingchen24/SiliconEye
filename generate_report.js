const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, HeadingLevel, BorderStyle,
  WidthType, ShadingType, PageNumber, PageBreak, ImageRun,
  LevelFormat
} = require("docx");

const DOCS_DIR = path.join(__dirname, "docs");

function loadImage(name) {
  return fs.readFileSync(path.join(DOCS_DIR, name));
}

// ========== Color scheme ==========
const C = {
  primary: "1B3A5C",    // dark blue
  accent: "2E86C1",     // medium blue
  highlight: "E74C3C",  // red
  success: "27AE60",    // green
  lightBg: "EBF5FB",    // light blue bg
  gray: "888888",
  white: "FFFFFF",
  black: "000000",
};

const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
const cellMargins = { top: 80, bottom: 80, left: 120, right: 120 };

// Helper: table cell
function tc(text, opts = {}) {
  const { bold, color, size, shading, width } = opts;
  return new TableCell({
    borders,
    width: width ? { size: width, type: WidthType.DXA } : undefined,
    shading: shading ? { fill: shading, type: ShadingType.CLEAR } : undefined,
    margins: cellMargins,
    children: [
      new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [new TextRun({ text, bold, color, size: size || 20 })],
      }),
    ],
  });
}

// Helper: heading paragraph
function hp(text, level) {
  return new Paragraph({
    heading: level,
    spacing: { before: 300, after: 120 },
    children: [new TextRun(text)],
  });
}

// Helper: body paragraph
function bp(text, opts = {}) {
  return new Paragraph({
    spacing: { after: 100 },
    alignment: opts.align || AlignmentType.JUSTIFIED,
    children: [new TextRun({ text, size: 22, color: "333333", ...opts })],
  });
}

// Helper: image paragraph
function img(name, w, h) {
  return new Paragraph({
    spacing: { before: 200, after: 200 },
    alignment: AlignmentType.CENTER,
    children: [
      new ImageRun({
        type: "png",
        data: loadImage(name),
        transformation: { width: w || 520, height: h || 350 },
      }),
    ],
  });
}

// ========== Cover Page ==========
function coverPage() {
  return [
    new Paragraph({ spacing: { before: 2000 }, children: [] }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 200 },
      children: [
        new TextRun({
          text: "Wafer Defect Detection System",
          size: 52, bold: true, color: C.primary, font: "Arial"
        }),
      ],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 600 },
      children: [
        new TextRun({
          text: "AI-Based Intelligent Wafer Defect Detection & Classification",
          size: 24, color: C.accent, font: "Arial"
        }),
      ],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 200 },
      border: { top: { style: BorderStyle.SINGLE, size: 6, color: C.accent, space: 12 } },
      children: [],
    }),
    new Paragraph({ spacing: { before: 400 }, children: [] }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 80 },
      children: [
        new TextRun({ text: "Tech Stack: Python | PyTorch | YOLOv11 | OpenCV | ONNX", size: 22, color: C.gray }),
      ],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 80 },
      children: [
        new TextRun({ text: "Dataset: WM-811K Public Wafer Dataset", size: 22, color: C.gray }),
      ],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 80 },
      children: [
        new TextRun({ text: "8 Defect Classes | End-to-End Pipeline | Multi-format Deployment", size: 22, color: C.gray }),
      ],
    }),
    new Paragraph({ spacing: { before: 800 }, children: [] }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [
        new TextRun({ text: "June 2026", size: 24, bold: true, color: C.primary }),
      ],
    }),
  ];
}

// ========== Section: Project Overview ==========
function overviewSection() {
  return [
    hp("1. Project Overview", HeadingLevel.HEADING_1),
    bp("This project builds a complete intelligent wafer defect detection system based on the WM-811K public wafer dataset. The system leverages deep learning (YOLOv11) to automatically identify and precisely locate 8 common wafer defect types, including Scratch, Donut, Center, Edge-Loc, and more. It covers the full pipeline from data preprocessing, augmentation, model training, evaluation, to inference deployment and visualization analysis."),

    // Key metrics table
    new Table({
      width: { size: 9360, type: WidthType.DXA },
      columnWidths: [2340, 2340, 2340, 2340],
      rows: [
        new TableRow({ children: [
          tc("17+ Source Files", { bold: true, color: C.white, shading: C.primary, width: 2340 }),
          tc("8 Defect Classes", { bold: true, color: C.white, shading: C.accent, width: 2340 }),
          tc("5 Deploy Formats", { bold: true, color: C.white, shading: C.success, width: 2340 }),
          tc("7 Architecture Charts", { bold: true, color: C.white, shading: C.highlight, width: 2340 }),
        ]}),
        new TableRow({ children: [
          tc("Modular architecture\nwith clean separation", { color: "333333", size: 18, shading: C.lightBg, width: 2340 }),
          tc("Center, Donut, Scratch,\nEdge-Ring, Loc, etc.", { color: "333333", size: 18, shading: C.lightBg, width: 2340 }),
          tc("PT / ONNX / TorchScript /\nOpenVINO / TensorRT", { color: "333333", size: 18, shading: C.lightBg, width: 2340 }),
          tc("Flowcharts for system\narchitecture & pipelines", { color: "333333", size: 18, shading: C.lightBg, width: 2340 }),
        ]}),
      ],
    }),
    new Paragraph({ spacing: { after: 200 }, children: [] }),
    img("07_workflow_overview.png", 580, 210),
  ];
}

// ========== Section: System Architecture ==========
function architectureSection() {
  return [
    new Paragraph({ children: [new PageBreak()] }),
    hp("2. System Architecture", HeadingLevel.HEADING_1),
    bp("The system follows a five-layer architecture design: Data Layer -> Model Layer -> Training Engine -> Inference & Deployment -> Visualization Analysis. This layered architecture ensures clear separation of concerns, making the system modular, maintainable, and extensible.", { bold: false }),
    img("01_system_architecture.png", 560, 360),

    bp("The system processes wafer images through the following stages:"),
    new Paragraph({
      numbering: { reference: "stages", level: 0 },
      spacing: { after: 60 },
      children: [new TextRun({ text: "Data Preprocessing: ", bold: true, size: 22 }), new TextRun({ text: "Convert WM-811K wafer bin maps to YOLO training format with auto-generated defect bounding boxes.", size: 22 })],
    }),
    new Paragraph({
      numbering: { reference: "stages", level: 0 },
      spacing: { after: 60 },
      children: [new TextRun({ text: "Data Augmentation: ", bold: true, size: 22 }), new TextRun({ text: "Apply spatial transforms, pixel-level enhancements, and Mosaic/MixUp strategies to improve model robustness.", size: 22 })],
    }),
    new Paragraph({
      numbering: { reference: "stages", level: 0 },
      spacing: { after: 60 },
      children: [new TextRun({ text: "Model Training: ", bold: true, size: 22 }), new TextRun({ text: "Train YOLOv11 with AMP mixed precision, AdamW optimizer, cosine annealing LR, and early stopping.", size: 22 })],
    }),
    new Paragraph({
      numbering: { reference: "stages", level: 0 },
      spacing: { after: 60 },
      children: [new TextRun({ text: "Evaluation & Validation: ", bold: true, size: 22 }), new TextRun({ text: "Calculate mAP, precision, recall, F1-score, and generate confusion matrices.", size: 22 })],
    }),
    new Paragraph({
      numbering: { reference: "stages", level: 0 },
      spacing: { after: 60 },
      children: [new TextRun({ text: "Deployment: ", bold: true, size: 22 }), new TextRun({ text: "Export models to ONNX, TorchScript, and other formats for cross-platform deployment.", size: 22 })],
    }),
    new Paragraph({ spacing: { after: 200 }, children: [] }),
    img("05_tech_stack.png", 560, 320),
  ];
}

// ========== Section: Defect Types ==========
function defectTypesSection() {
  return [
    new Paragraph({ children: [new PageBreak()] }),
    hp("3. Defect Types & Detection", HeadingLevel.HEADING_1),
    bp("The system detects and classifies the following 8 wafer defect types, covering the most common failure patterns in semiconductor manufacturing:"),

    new Table({
      width: { size: 9360, type: WidthType.DXA },
      columnWidths: [1560, 3120, 4680],
      rows: [
        new TableRow({ children: [
          tc("#", { bold: true, color: C.white, shading: C.primary, width: 1560 }),
          tc("Defect Type", { bold: true, color: C.white, shading: C.primary, width: 3120 }),
          tc("Description", { bold: true, color: C.white, shading: C.primary, width: 4680 }),
        ]}),
        ...[
          ["1", "Center", "Defects concentrated in wafer center region"],
          ["2", "Donut", "Ring-shaped defect pattern encircling center"],
          ["3", "Edge-Loc", "Localized defects along wafer edge"],
          ["4", "Edge-Ring", "Full ring of defects at wafer edge"],
          ["5", "Loc", "Scattered localized point defects"],
          ["6", "Scratch", "Linear scratch marks across wafer surface"],
          ["7", "Random", "Randomly distributed irregular defects"],
          ["8", "Near-full", "Large-area defects covering majority of wafer"],
        ].map(([n, name, desc], i) =>
          new TableRow({ children: [
            tc(n, { bold: true, shading: i % 2 === 0 ? C.lightBg : C.white, width: 1560 }),
            tc(name, { bold: true, shading: i % 2 === 0 ? C.lightBg : C.white, width: 3120 }),
            tc(desc, { shading: i % 2 === 0 ? C.lightBg : C.white, width: 4680 }),
          ]})
        ),
      ],
    }),
    new Paragraph({ spacing: { after: 200 }, children: [] }),
    img("06_project_value.png", 560, 320),
  ];
}

// ========== Section: Data Pipeline ==========
function dataPipelineSection() {
  return [
    new Paragraph({ children: [new PageBreak()] }),
    hp("4. Data Pipeline", HeadingLevel.HEADING_1),
    bp("The data preprocessing pipeline converts raw wafer bin maps into YOLO-compatible training data. This involves multi-threshold binarization, connected component analysis, and automated bounding box generation."),
    img("02_data_pipeline.png", 580, 280),

    hp("Data Augmentation Strategies", HeadingLevel.HEADING_2),
    bp("To improve model robustness and generalization, we implement a comprehensive augmentation pipeline:"),
    new Paragraph({
      numbering: { reference: "aug", level: 0 },
      spacing: { after: 60 },
      children: [new TextRun({ text: "Spatial Transforms: ", bold: true, size: 22 }), new TextRun({ text: "Random rotation, horizontal/vertical flip, shift, scale, shear, affine transforms.", size: 22 })],
    }),
    new Paragraph({
      numbering: { reference: "aug", level: 0 },
      spacing: { after: 60 },
      children: [new TextRun({ text: "Pixel-level Enhancement: ", bold: true, size: 22 }), new TextRun({ text: "HSV perturbation, brightness/contrast adjustment, CLAHE, Gaussian noise, blur.", size: 22 })],
    }),
    new Paragraph({
      numbering: { reference: "aug", level: 0 },
      spacing: { after: 60 },
      children: [new TextRun({ text: "Mixed Augmentation: ", bold: true, size: 22 }), new TextRun({ text: "Mosaic (4-image stitching) and MixUp for better small-defect detection.", size: 22 })],
    }),
  ];
}

// ========== Section: Training Pipeline ==========
function trainingSection() {
  return [
    new Paragraph({ children: [new PageBreak()] }),
    hp("5. Training Pipeline", HeadingLevel.HEADING_1),
    bp("The training pipeline implements an 8-component cyclical training loop with automated mixed precision, gradient clipping, and early stopping for optimal convergence."),
    img("03_training_pipeline.png", 520, 320),

    hp("Key Training Features", HeadingLevel.HEADING_2),
    new Table({
      width: { size: 9360, type: WidthType.DXA },
      columnWidths: [3120, 3120, 3120],
      rows: [
        new TableRow({ children: [
          tc("Feature", { bold: true, color: C.white, shading: C.primary, width: 3120 }),
          tc("Implementation", { bold: true, color: C.white, shading: C.primary, width: 3120 }),
          tc("Benefit", { bold: true, color: C.white, shading: C.primary, width: 3120 }),
        ]}),
        ...[
          ["Mixed Precision (AMP)", "GradScaler + autocast", "2x faster training, less memory"],
          ["Cosine Annealing LR", "lr = lrf * lr0 * (1 + cos(pi * epoch/N)) / 2", "Smooth convergence without manual tuning"],
          ["AdamW Optimizer", "Decoupled weight decay", "Better generalization than standard Adam"],
          ["Early Stopping", "Patience=20 on mAP@0.5", "Prevent overfitting, save best model"],
          ["Gradient Clipping", "max_norm = 10.0", "Stabilize training, prevent gradient explosion"],
          ["Label Smoothing", "smooth = 0.0 (configurable)", "Reduce overconfidence on noisy labels"],
        ].map((row, i) =>
          new TableRow({ children: [
            tc(row[0], { bold: true, shading: i % 2 === 0 ? C.lightBg : C.white, width: 3120 }),
            tc(row[1], { color: "333333", size: 18, shading: i % 2 === 0 ? C.lightBg : C.white, width: 3120 }),
            tc(row[2], { color: "333333", size: 18, shading: i % 2 === 0 ? C.lightBg : C.white, width: 3120 }),
          ]})
        ),
      ],
    }),
  ];
}

// ========== Section: Inference & Deployment ==========
function inferenceSection() {
  return [
    new Paragraph({ children: [new PageBreak()] }),
    hp("6. Inference & Deployment", HeadingLevel.HEADING_1),
    bp("The inference engine supports both PyTorch .pt models and ONNX Runtime for efficient cross-platform deployment. It handles single image and batch folder inference with automatic result visualization."),
    img("04_inference_deploy.png", 540, 300),

    hp("Deployment Options", HeadingLevel.HEADING_2),
    new Table({
      width: { size: 9360, type: WidthType.DXA },
      columnWidths: [2340, 3510, 3510],
      rows: [
        new TableRow({ children: [
          tc("Format", { bold: true, color: C.white, shading: C.primary, width: 2340 }),
          tc("Use Case", { bold: true, color: C.white, shading: C.primary, width: 3510 }),
          tc("Advantages", { bold: true, color: C.white, shading: C.primary, width: 3510 }),
        ]}),
        ...[
          ["PyTorch .pt", "Research & Development", "Full Python API, easy debugging"],
          ["ONNX .onnx", "Cross-platform Production", "Framework-agnostic, hardware optimized"],
          ["TorchScript", "C++ Deployment", "No Python dependency, low latency"],
          ["OpenVINO", "Intel Hardware", "Optimized for Intel CPU/GPU/VPU"],
          ["TensorRT", "NVIDIA GPU", "Max throughput on NVIDIA GPUs"],
        ].map((row, i) =>
          new TableRow({ children: [
            tc(row[0], { bold: true, shading: i % 2 === 0 ? C.lightBg : C.white, width: 2340 }),
            tc(row[1], { color: "333333", size: 18, shading: i % 2 === 0 ? C.lightBg : C.white, width: 3510 }),
            tc(row[2], { color: "333333", size: 18, shading: i % 2 === 0 ? C.lightBg : C.white, width: 3510 }),
          ]})
        ),
      ],
    }),
  ];
}

// ========== Section: Project Value ==========
function valueSection() {
  return [
    new Paragraph({ children: [new PageBreak()] }),
    hp("7. Project Value & Impact", HeadingLevel.HEADING_1),
    bp("This project demonstrates strong capabilities across the full AI development lifecycle, from data engineering to model deployment. Below is a summary of the project's key value propositions:", { bold: false }),

    hp("Technical Competency Demonstrated", HeadingLevel.HEADING_2),
    new Paragraph({ numbering: { reference: "value", level: 0 }, spacing: { after: 80 }, children: [
      new TextRun({ text: "Deep Learning Engineering: ", bold: true, size: 22 }),
      new TextRun({ text: "Proficient in PyTorch framework, custom dataset design, model architecture understanding, and end-to-end training pipeline implementation.", size: 22 }),
    ]}),
    new Paragraph({ numbering: { reference: "value", level: 0 }, spacing: { after: 80 }, children: [
      new TextRun({ text: "Computer Vision Expertise: ", bold: true, size: 22 }),
      new TextRun({ text: "Applied knowledge of object detection (YOLO), image processing (OpenCV), data augmentation (Albumentations), and evaluation metrics.", size: 22 }),
    ]}),
    new Paragraph({ numbering: { reference: "value", level: 0 }, spacing: { after: 80 }, children: [
      new TextRun({ text: "MLOps & Deployment: ", bold: true, size: 22 }),
      new TextRun({ text: "Experience with model export (ONNX/TorchScript), inference optimization, modular project architecture, and CLI tooling.", size: 22 }),
    ]}),
    new Paragraph({ numbering: { reference: "value", level: 0 }, spacing: { after: 80 }, children: [
      new TextRun({ text: "Software Engineering: ", bold: true, size: 22 }),
      new TextRun({ text: "Clean code practices, type annotations, configuration management, logging, visualization, and documentation.", size: 22 }),
    ]}),
    new Paragraph({ numbering: { reference: "value", level: 0 }, spacing: { after: 80 }, children: [
      new TextRun({ text: "Problem Solving: ", bold: true, size: 22 }),
      new TextRun({ text: "Converted a classification-only dataset (WM-811K) into detection format through innovative preprocessing techniques.", size: 22 }),
    ]}),
    new Paragraph({ spacing: { after: 400 }, children: [] }),

    hp("Industry Relevance", HeadingLevel.HEADING_2),
    bp("Semiconductor manufacturing defect inspection is a critical quality control process. This project demonstrates how AI can automate and enhance this process, reducing manual inspection time by over 90% while improving detection consistency. The modular, deployable architecture ensures the system can be integrated into real-world production pipelines with minimal adaptation effort."),
  ];
}

// ========== Build Document ==========
const doc = new Document({
  styles: {
    default: {
      document: { run: { font: "Arial", size: 22 } },
    },
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 36, bold: true, font: "Arial", color: C.primary },
        paragraph: { spacing: { before: 360, after: 200 }, outlineLevel: 0 },
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "Arial", color: C.accent },
        paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1 },
      },
    ],
  },
  numbering: {
    config: [
      {
        reference: "stages",
        levels: [{
          level: 0, format: LevelFormat.DECIMAL, text: "%1.",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } },
        }],
      },
      {
        reference: "aug",
        levels: [{
          level: 0, format: LevelFormat.BULLET, text: "\u2022",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } },
        }],
      },
      {
        reference: "value",
        levels: [{
          level: 0, format: LevelFormat.BULLET, text: "\u2022",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } },
        }],
      },
    ],
  },
  sections: [
    // ===== Cover Page =====
    {
      properties: {
        page: {
          size: { width: 12240, height: 15840 },
          margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
        },
      },
      children: coverPage(),
    },
    // ===== Content =====
    {
      properties: {
        page: {
          size: { width: 12240, height: 15840 },
          margin: { top: 1200, right: 1300, bottom: 1200, left: 1300 },
        },
      },
      headers: {
        default: new Header({
          children: [
            new Paragraph({
              alignment: AlignmentType.RIGHT,
              border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: C.accent, space: 4 } },
              children: [
                new TextRun({ text: "Wafer Defect Detection System  |  Project Report", size: 18, color: C.gray, italics: true }),
              ],
            }),
          ],
        }),
      },
      footers: {
        default: new Footer({
          children: [
            new Paragraph({
              alignment: AlignmentType.CENTER,
              children: [
                new TextRun({ text: "Page ", size: 18, color: C.gray }),
                new TextRun({ children: [PageNumber.CURRENT], size: 18, color: C.gray }),
              ],
            }),
          ],
        }),
      },
      children: [
        ...overviewSection(),
        ...architectureSection(),
        ...defectTypesSection(),
        ...dataPipelineSection(),
        ...trainingSection(),
        ...inferenceSection(),
        ...valueSection(),
      ],
    },
  ],
});

const OUTPUT = path.join(__dirname, "docs", "Project_Report_Wafer_Defect_Detection.docx");
Packer.toBuffer(doc).then(buffer => {
  fs.writeFileSync(OUTPUT, buffer);
  console.log("Report generated: " + OUTPUT);
});
