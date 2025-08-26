package com.example.brain;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;

public class TumorModel {
    private Interpreter interpreter;
    private final int[] outputShape = new int[]{1, 128, 128, 3}; // Define output shape as a constant or variable
    private final DataType outputDataType = DataType.FLOAT32;    // Define output data type

    // Initialize the model
    public TumorModel(Context context, String modelFilename) throws IOException {
        interpreter = new Interpreter(loadModelFile(context, modelFilename));
    }

    // Static factory method to create an instance
    // It's often good practice for model classes to take only Context if that's all they need for loading
    public static TumorModel newInstance(Context context) throws IOException {
        // Assuming your model file is always named "TumorModel.tflite" in assets
        return new TumorModel(context, "tumor_model.tflite");
    }

    // Load the model file from the assets
    private MappedByteBuffer loadModelFile(Context context, String modelFilename) throws IOException {
        AssetFileDescriptor fileDescriptor = context.getAssets().openFd(modelFilename);
        FileInputStream inputStream = new FileInputStream(fileDescriptor.getFileDescriptor());
        FileChannel fileChannel = inputStream.getChannel();
        long startOffset = fileDescriptor.getStartOffset();
        long declaredLength = fileDescriptor.getDeclaredLength();
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
    }

    // Run inference
    public TensorBuffer runInference(ByteBuffer inputBuffer) {
        // Ensure inputBuffer is rewound before interpreter.run() if it was manipulated after creation
        // inputBuffer.rewind(); // Usually done before loading if necessary

        TensorBuffer outputBuffer = TensorBuffer.createFixedSize(outputShape, outputDataType);
        // The outputBuffer's internal ByteBuffer needs to be rewound before the interpreter writes to it.
        // The TensorBuffer.createFixedSize already provides a buffer ready for writing.
        // However, if you were to get the buffer and manipulate its position, you'd need rewind.
        // interpreter.run() expects the output buffer to be ready to be filled.
        interpreter.run(inputBuffer, outputBuffer.getBuffer()); // .rewind() might not be needed here if buffer is fresh
        return outputBuffer;
    }

    // Close the interpreter when done
    public void close() {
        if (interpreter != null) {
            interpreter.close();
            interpreter = null; // Good practice to nullify after closing
        }
    }
}
