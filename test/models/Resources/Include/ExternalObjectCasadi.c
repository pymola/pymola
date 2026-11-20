#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "ModelicaUtilities.h"

typedef struct {
    double *array;
    size_t size;
} MyTable;

static int liveTables = 0;
/* 1 if a MyTable was destroyed last, 2 if a Shifted was */
static int lastClosedKind = 0;

int countMyTables(void) {
    return liveTables;
}

int lastClosed(void) {
    return lastClosedKind;
}

void *initMyTable(const double *vals, size_t size) {
    MyTable *table = malloc(sizeof(MyTable));
    table->array = malloc(size * sizeof(double));
    memcpy(table->array, vals, size * sizeof(double));
    table->size = size;
    liveTables++;
    return table;
}

void closeMyTable(void *object) {
    MyTable *table = object;
    free(table->array);
    free(table);
    liveTables--;
    lastClosedKind = 1;
}

double interpolateMyTable(void *object, double u) {
    MyTable *table = object;
    if (u < 0 || u > table->size - 1) {
        ModelicaFormatError("interpolateMyTable: %g is outside of the table", u);
    }
    size_t i = (size_t)u < table->size - 1 ? (size_t)u : table->size - 2;
    return table->array[i] + (u - i) * (table->array[i + 1] - table->array[i]);
}

double interpolateMyTableDer(void *object, double u, double der_u) {
    MyTable *table = object;
    size_t i = (size_t)u < table->size - 1 ? (size_t)u : table->size - 2;
    return (table->array[i + 1] - table->array[i]) * der_u;
}

int stringLength(const char *s) {
    return (int)strlen(s);
}

typedef struct {
    MyTable *table;
    int shift;
} Shifted;

void *initShifted(void *table, int shift) {
    Shifted *shifted = malloc(sizeof(Shifted));
    shifted->table = table;
    shifted->shift = shift;
    return shifted;
}

void closeShifted(void *object) {
    free(object);
    lastClosedKind = 2;
}

double interpolateShifted(void *object, double u) {
    Shifted *shifted = object;
    return interpolateMyTable(shifted->table, u) + shifted->shift;
}
