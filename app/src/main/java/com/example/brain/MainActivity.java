package com.example.brain;

import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.view.View;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;

import com.google.android.material.appbar.MaterialToolbar;
import com.google.android.material.button.MaterialButton;
import com.google.android.material.card.MaterialCardView;

import org.tensorflow.lite.support.tensorbuffer.TensorBuffer;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {
    private static final String TAG = "MainActivity";
    private static final int INPUT_IMAGE_WIDTH = 128;
    private static final int INPUT_IMAGE_HEIGHT = 128;
    private static final int NUM_CHANNELS = 3;
    private static final int BYTES_PER_CHANNEL_FLOAT = 4;

    private MaterialCardView imageCardView;
    private ImageView imageView;
    private ImageView placeholderIcon;
    private TextView placeholderText;
    private MaterialButton predictButton;
    private TextView resultTextView;

    private Bitmap selectedImageBitmap;
    private TumorModel tumorModel;
    private final ExecutorService executorService = Executors.newSingleThreadExecutor();

    private final ActivityResultLauncher<String> imagePickerLauncher =
            registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
                if (uri != null) {
                    handleImageSelection(uri);
                } else {
                    Toast.makeText(this, "No image selected", Toast.LENGTH_SHORT).show();
                }
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        // Toolbar setup
        MaterialToolbar toolbar = findViewById(R.id.topAppBar);
        setSupportActionBar(toolbar);
        toolbar.setNavigationOnClickListener(v -> finish());

        imageCardView = findViewById(R.id.imageCardView);
        imageView = findViewById(R.id.imageView);
        placeholderIcon = findViewById(R.id.placeholderIcon);
        placeholderText = findViewById(R.id.placeholderText);
        predictButton = findViewById(R.id.predictButton);
        resultTextView = findViewById(R.id.resultTextView);

        predictButton.setEnabled(false);

        try {
            tumorModel = TumorModel.newInstance(getApplicationContext());
        } catch (IOException e) {
            Log.e(TAG, "Error initializing TumorModel", e);
            resultTextView.setText("Error: Could not load TFLite model.");
            Toast.makeText(this, "Failed to load model", Toast.LENGTH_LONG).show();
        }

        imageCardView.setOnClickListener(view -> imagePickerLauncher.launch("image/*"));

        predictButton.setOnClickListener(view -> {
            if (selectedImageBitmap != null && tumorModel != null) {
                predictButton.setEnabled(false);
                resultTextView.setText("Processing...");
                runInference();
            } else {
                Toast.makeText(this, "Please select an image first", Toast.LENGTH_SHORT).show();
            }
        });
    }

    private void handleImageSelection(Uri uri) {
        try {
            selectedImageBitmap = MediaStore.Images.Media.getBitmap(this.getContentResolver(), uri);
            imageView.setImageBitmap(selectedImageBitmap);
            predictButton.setEnabled(true);
            resultTextView.setText("Image selected. Click Predict.");

            placeholderIcon.setVisibility(View.GONE);
            placeholderText.setVisibility(View.GONE);
        } catch (IOException e) {
            Log.e(TAG, "Error loading bitmap from URI", e);
            Toast.makeText(this, "Failed to load image", Toast.LENGTH_SHORT).show();
        }
    }

    private ByteBuffer convertBitmapToByteBuffer(Bitmap bitmap) {
        Bitmap resizedBitmap = Bitmap.createScaledBitmap(bitmap, INPUT_IMAGE_WIDTH, INPUT_IMAGE_HEIGHT, true);

        ByteBuffer byteBuffer = ByteBuffer.allocateDirect(
                1 * INPUT_IMAGE_WIDTH * INPUT_IMAGE_HEIGHT * NUM_CHANNELS * BYTES_PER_CHANNEL_FLOAT);
        byteBuffer.order(ByteOrder.nativeOrder());

        int[] intValues = new int[INPUT_IMAGE_WIDTH * INPUT_IMAGE_HEIGHT];
        resizedBitmap.getPixels(intValues, 0, resizedBitmap.getWidth(), 0, 0, resizedBitmap.getWidth(), resizedBitmap.getHeight());

        int pixel = 0;
        for (int i = 0; i < INPUT_IMAGE_WIDTH; ++i) {
            for (int j = 0; j < INPUT_IMAGE_HEIGHT; ++j) {
                final int val = intValues[pixel++];
                byteBuffer.putFloat((val >> 16) & 0xFF);
                byteBuffer.putFloat((val >> 8) & 0xFF);
                byteBuffer.putFloat(val & 0xFF);
            }
        }
        byteBuffer.rewind();
        return byteBuffer;
    }

    private void runInference() {
        executorService.execute(() -> {
            try {
                ByteBuffer inputBuffer = convertBitmapToByteBuffer(selectedImageBitmap);
                TensorBuffer outputFeature0 = tumorModel.runInference(inputBuffer);
                final String resultText = processClassifierOutput(outputFeature0);

                runOnUiThread(() -> {
                    resultTextView.setText(resultText);
                    predictButton.setEnabled(true);
                });
            } catch (Exception e) {
                Log.e(TAG, "Error during inference", e);
                runOnUiThread(() -> {
                    resultTextView.setText("Error during inference: " + e.getMessage());
                    predictButton.setEnabled(true);
                    Toast.makeText(MainActivity.this, "Inference failed", Toast.LENGTH_SHORT).show();
                });
            }
        });
    }

    private String processClassifierOutput(TensorBuffer outputBuffer) {
        float[] probabilities = outputBuffer.getFloatArray();
        String[] labels = {"Yes, Tumor Detected", "No Tumor Detected"};

        int maxIndex = -1;
        float maxProbability = 0.0f;
        for (int i = 0; i < probabilities.length; i++) {
            if (probabilities[i] > maxProbability) {
                maxProbability = probabilities[i];
                maxIndex = i;
            }
        }

        if (maxIndex != -1) {
            return String.format(Locale.US,
                    "Result: %s\nConfidence: %.1f%%",
                    labels[maxIndex],
                    maxProbability * 100
            );
        } else {
            return "Could not determine result.";
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        executorService.shutdown();
        if (tumorModel != null) {
            tumorModel.close();
        }
    }
}
