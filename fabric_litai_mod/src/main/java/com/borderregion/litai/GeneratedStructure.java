package com.borderregion.litai;

import java.util.List;

final class GeneratedStructure {
    String id;
    int[] size;
    List<GeneratedBlock> blocks;

    boolean isValid() {
        return size != null && size.length == 3 && blocks != null;
    }
}
