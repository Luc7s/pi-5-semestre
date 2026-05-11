-- CreateTable
CREATE TABLE "CsvFile" (
    "id" TEXT NOT NULL PRIMARY KEY,
    "name" TEXT NOT NULL,
    "uploadedAt" DATETIME NOT NULL,
    "rowCount" INTEGER NOT NULL,
    "rawText" TEXT NOT NULL,
    "hasIaCols" BOOLEAN NOT NULL,
    "savedOffline" BOOLEAN NOT NULL DEFAULT true,
    "createdAt" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);
