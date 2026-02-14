package learning.AI;

import java.io.*;

class Controller {
	static void outputDirectoryCheck(String path) throws IOException {
		File outputDirectory = new File(path).getParentFile();
		if (!outputDirectory.exists()) {
			boolean created = outputDirectory.mkdirs();
            if (!created) {
            	IOException e = new IOException("Unable to create directory - " + outputDirectory.getAbsolutePath());
                throw e;
            }
		}
	}
}